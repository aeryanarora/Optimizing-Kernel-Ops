// 3D 7-point Jacobi stencil, double precision.
// next[i][j][k] = w_own*curr[i][j][k] + w_nbr*(6 face neighbours)
//
// Stage 1-2 kernels are lifted directly from the original assignment
// (stencil_3d_7pt, stencil_3d_7pt_licm_unrolled, and the tiled+LICM variant --
// stage 2 here is "LICM + 4-way k-unroll + ij-tiling", matching the
// assignment's own naming rather than inventing a new technique). Stage 3
// replaces the manual scalar unroll with explicit AVX2 (4 doubles/iteration)
// over k, since the assignment's own unroll factor of 4 maps directly onto an
// AVX2 register width for doubles. Stage 4 is the assignment's OpenMP
// "collapse(2)" version applied to the tiled+LICM structure.

#include <omp.h>
#include <immintrin.h>

#include "../../../common/bench.h"

#ifndef TI
#define TI 8
#endif
#ifndef TJ
#define TJ 16
#endif

static const double W_OWN = 1.0 / 7.0;
static const double W_NBR = 1.0 / 7.0;

// ------------------------------------------------------------- 1. baseline
__attribute__((optimize("no-tree-vectorize")))
void stencil3d_baseline(int N, const double* curr, double* next) {
  for (int i = 1; i < N - 1; ++i)
    for (int j = 1; j < N - 1; ++j)
      for (int k = 1; k < N - 1; ++k) {
        double s = 0.0;
        s += curr[(size_t)(i + 1) * N * N + j * N + k];
        s += curr[(size_t)(i - 1) * N * N + j * N + k];
        s += curr[(size_t)i * N * N + (j + 1) * N + k];
        s += curr[(size_t)i * N * N + (j - 1) * N + k];
        s += curr[(size_t)i * N * N + j * N + (k + 1)];
        s += curr[(size_t)i * N * N + j * N + (k - 1)];
        next[(size_t)i * N * N + j * N + k] = W_OWN * curr[(size_t)i * N * N + j * N + k] + W_NBR * s;
      }
}

// --------------------------------------------------------------- 2. cpu-opt
// LICM (hoist row/plane base pointers) + ij-tiling, exactly as in the
// original assignment's stencil_3d_7pt_tiled_ij_licm.
__attribute__((optimize("no-tree-vectorize")))
void stencil3d_tiled_licm(int N, const double* curr, double* next) {
  const size_t stride_i = (size_t)N * N;
  for (int ii = 1; ii < N - 1; ii += TI) {
    const int iimax = std::min(N - 1, ii + TI);
    for (int jj = 1; jj < N - 1; jj += TJ) {
      const int jjmax = std::min(N - 1, jj + TJ);
      for (int i = ii; i < iimax; ++i) {
        const double* plus_i = curr + (size_t)(i + 1) * stride_i;
        const double* minus_i = curr + (size_t)(i - 1) * stride_i;
        const double* base_i = curr + (size_t)i * stride_i;
        double* o = next + (size_t)i * stride_i;
        for (int j = jj; j < jjmax; ++j) {
          const double* base_ij = base_i + (size_t)j * N;
          const double* minus_j = base_i + (size_t)(j - 1) * N;
          const double* plus_j = base_i + (size_t)(j + 1) * N;
          const double* plus_ij = plus_i + (size_t)j * N;
          const double* minus_ij = minus_i + (size_t)j * N;
          double* out = o + (size_t)j * N;
          for (int k = 1; k < N - 1; ++k) {
            double s = plus_ij[k] + minus_ij[k] + plus_j[k] + minus_j[k] +
                      base_ij[k + 1] + base_ij[k - 1];
            out[k] = W_OWN * base_ij[k] + W_NBR * s;
          }
        }
      }
    }
  }
}

// ------------------------------------------------------------------ 3. simd
// Same tiled+LICM structure, but the k-loop is explicit AVX2 (4 doubles/iter)
// instead of scalar. The two vertical/lateral neighbours (i+-1, j+-1) are
// aligned-stride vector loads from adjacent planes/rows; the k+-1 neighbours
// are the same row shifted by one double, so they're unavoidably unaligned --
// same tradeoff as the 2D stencil, one dimension up.
void stencil3d_simd(int N, const double* curr, double* next) {
  const size_t stride_i = (size_t)N * N;
  const __m256d vwo = _mm256_set1_pd(W_OWN);
  const __m256d vwn = _mm256_set1_pd(W_NBR);
  for (int ii = 1; ii < N - 1; ii += TI) {
    const int iimax = std::min(N - 1, ii + TI);
    for (int jj = 1; jj < N - 1; jj += TJ) {
      const int jjmax = std::min(N - 1, jj + TJ);
      for (int i = ii; i < iimax; ++i) {
        const double* plus_i = curr + (size_t)(i + 1) * stride_i;
        const double* minus_i = curr + (size_t)(i - 1) * stride_i;
        const double* base_i = curr + (size_t)i * stride_i;
        double* o = next + (size_t)i * stride_i;
        for (int j = jj; j < jjmax; ++j) {
          const double* base_ij = base_i + (size_t)j * N;
          const double* minus_j = base_i + (size_t)(j - 1) * N;
          const double* plus_j = base_i + (size_t)(j + 1) * N;
          const double* plus_ij = plus_i + (size_t)j * N;
          const double* minus_ij = minus_i + (size_t)j * N;
          double* out = o + (size_t)j * N;

          int k = 1;
          const int kvec_end = 1 + ((N - 2) / 4) * 4;
          for (; k < kvec_end; k += 4) {
            __m256d c = _mm256_loadu_pd(base_ij + k);
            __m256d pi = _mm256_loadu_pd(plus_ij + k);
            __m256d mi = _mm256_loadu_pd(minus_ij + k);
            __m256d pj = _mm256_loadu_pd(plus_j + k);
            __m256d mj = _mm256_loadu_pd(minus_j + k);
            __m256d pk = _mm256_loadu_pd(base_ij + k + 1);
            __m256d mk = _mm256_loadu_pd(base_ij + k - 1);
            __m256d s = _mm256_add_pd(_mm256_add_pd(pi, mi), _mm256_add_pd(pj, mj));
            s = _mm256_add_pd(s, _mm256_add_pd(pk, mk));
            __m256d out_v = _mm256_add_pd(_mm256_mul_pd(vwo, c), _mm256_mul_pd(vwn, s));
            _mm256_storeu_pd(out + k, out_v);
          }
          for (; k < N - 1; ++k) {
            double s = plus_ij[k] + minus_ij[k] + plus_j[k] + minus_j[k] +
                      base_ij[k + 1] + base_ij[k - 1];
            out[k] = W_OWN * base_ij[k] + W_NBR * s;
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------- 4. openmp
// Same "collapse(2)" idea as the assignment's openmp_transformed kernel:
// parallelise over the (ii,jj) tile grid so each thread owns whole tiles.
void stencil3d_omp(int N, const double* curr, double* next) {
  const size_t stride_i = (size_t)N * N;
  const __m256d vwo = _mm256_set1_pd(W_OWN);
  const __m256d vwn = _mm256_set1_pd(W_NBR);
  const int n_ii = (N - 2 + TI - 1) / TI;
  const int n_jj = (N - 2 + TJ - 1) / TJ;

#pragma omp parallel for collapse(2) schedule(static)
  for (int bi = 0; bi < n_ii; ++bi) {
    for (int bj = 0; bj < n_jj; ++bj) {
      const int ii = 1 + bi * TI, jj = 1 + bj * TJ;
      const int iimax = std::min(N - 1, ii + TI);
      const int jjmax = std::min(N - 1, jj + TJ);
      for (int i = ii; i < iimax; ++i) {
        const double* plus_i = curr + (size_t)(i + 1) * stride_i;
        const double* minus_i = curr + (size_t)(i - 1) * stride_i;
        const double* base_i = curr + (size_t)i * stride_i;
        double* o = next + (size_t)i * stride_i;
        for (int j = jj; j < jjmax; ++j) {
          const double* base_ij = base_i + (size_t)j * N;
          const double* minus_j = base_i + (size_t)(j - 1) * N;
          const double* plus_j = base_i + (size_t)(j + 1) * N;
          const double* plus_ij = plus_i + (size_t)j * N;
          const double* minus_ij = minus_i + (size_t)j * N;
          double* out = o + (size_t)j * N;

          int k = 1;
          const int kvec_end = 1 + ((N - 2) / 4) * 4;
          for (; k < kvec_end; k += 4) {
            __m256d c = _mm256_loadu_pd(base_ij + k);
            __m256d pi = _mm256_loadu_pd(plus_ij + k);
            __m256d mi = _mm256_loadu_pd(minus_ij + k);
            __m256d pj = _mm256_loadu_pd(plus_j + k);
            __m256d mj = _mm256_loadu_pd(minus_j + k);
            __m256d pk = _mm256_loadu_pd(base_ij + k + 1);
            __m256d mk = _mm256_loadu_pd(base_ij + k - 1);
            __m256d s = _mm256_add_pd(_mm256_add_pd(pi, mi), _mm256_add_pd(pj, mj));
            s = _mm256_add_pd(s, _mm256_add_pd(pk, mk));
            __m256d out_v = _mm256_add_pd(_mm256_mul_pd(vwo, c), _mm256_mul_pd(vwn, s));
            _mm256_storeu_pd(out + k, out_v);
          }
          for (; k < N - 1; ++k) {
            double s = plus_ij[k] + minus_ij[k] + plus_j[k] + minus_j[k] +
                      base_ij[k + 1] + base_ij[k - 1];
            out[k] = W_OWN * base_ij[k] + W_NBR * s;
          }
        }
      }
    }
  }
}

// ----------------------------------------------------------------- driver
#ifndef TIMESTEPS
#define TIMESTEPS 20
#endif
using StencilFn = void (*)(int, const double*, double*);

int main(int argc, char** argv) {
  // Size choice: 32 .. 128. N^3 doubles grows fast (128^3 * 8B = 16MB per
  // buffer), so the sweep stays modest compared to the 2D case.
  const auto sizes = bench::sizes_from_args(argc, argv, {32, 48, 64, 96});

  bench::Runner runner("stencil3d", "GFLOP/s", "N");
  runner.set_threads(omp_get_max_threads());

  for (long long Nl : sizes) {
    const int N = (int)Nl;
    const size_t n = (size_t)N * N * N;

    double* init = bench::alloc_n<double>(n);
    double* ref = bench::alloc_n<double>(n);
    bench::fill_random(init, n, 13);

    {
      double* x = bench::alloc_n<double>(n);
      double* y = bench::alloc_n<double>(n);
      std::memcpy(x, init, n * sizeof(double));
      std::memcpy(y, init, n * sizeof(double));
      double* p = x; double* q = y;
      for (int t = 0; t < TIMESTEPS; ++t) { stencil3d_baseline(N, p, q); std::swap(p, q); }
      std::memcpy(ref, p, n * sizeof(double));
      free(x); free(y);
    }

    double* a = bench::alloc_n<double>(n);
    double* b = bench::alloc_n<double>(n);
    double* result = nullptr;
    auto make_run = [&](StencilFn fn) {
      return [&, fn] {
        std::memcpy(a, init, n * sizeof(double));
        std::memcpy(b, init, n * sizeof(double));
        double* p = a; double* q = b;
        for (int t = 0; t < TIMESTEPS; ++t) { fn(N, p, q); std::swap(p, q); }
        result = p;
      };
    };
    auto check = [&] { return bench::almost_equal(ref, result, n, 1e-9); };

    std::vector<bench::Variant> variants = {
      {bench::BASELINE, "naive i-j-k",       make_run(stencil3d_baseline),   check},
      {bench::CPU_OPT,  "LICM + ij-tiled",   make_run(stencil3d_tiled_licm), check},
      {bench::SIMD,     "AVX2 4-wide",       make_run(stencil3d_simd),       check},
      {bench::OPENMP,   "AVX2 + collapse(2)",make_run(stencil3d_omp),        check},
    };

    // 8 flops per interior point (6 adds combining neighbours + 1 add + 2 muls
    // for the weighted sum -> counted as 6+1 adds and 2 muls = 8 flops).
    const double gflop = 8.0 * (double)(N - 2) * (N - 2) * (N - 2) * TIMESTEPS / 1e9;
    runner.run(N, variants, [gflop](double ms) { return gflop / (ms / 1e3); });

    free(init); free(ref); free(a); free(b);
  }
  std::printf("\ntimesteps=%d | TI=%d TJ=%d | threads=%d\n", TIMESTEPS, TI, TJ,
              omp_get_max_threads());
  return 0;
}
