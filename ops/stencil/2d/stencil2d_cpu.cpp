// 2D 5-point Jacobi stencil, double precision.
//
//   next[i][j] = w * (curr[i][j] + N + S + E + W)
//
// Same optimisation ladder as the 3D stencil, one dimension down. Worth having
// both: the 2D case has a much better surface-to-volume ratio, so blocking
// matters less and vectorisation matters more, and comparing the two shows why
// tiling decisions do not transfer between dimensionalities.
//
//   1. baseline  Straight i-j loop, index arithmetic recomputed every iteration.
//   2. cpu-opt   LICM: hoist the row base pointers out of the inner loop so the
//                compiler emits pointer increments instead of a multiply per
//                access. Plus j-blocking so the three rows touched per output
//                (i-1, i, i+1) stay resident across the sweep.
//   3. simd      AVX2: four doubles per iteration. The N/S neighbours are
//                aligned vector loads from the adjacent rows; the E/W
//                neighbours are the same row shifted by one element, which
//                needs unaligned loads -- the classic stencil SIMD problem.
//   4. openmp    Row-blocked parallel for. Jacobi is embarrassingly parallel
//                within a timestep (next is written, curr only read), so no
//                synchronisation is needed until the buffer swap.
//
// Buffers are swapped rather than copied between timesteps; copying an N^2
// array each step would dominate the measurement entirely.

#include <immintrin.h>
#include <omp.h>

#include "../../../common/bench.h"

#ifndef TJ
#define TJ 256
#endif

static const double W = 1.0 / 5.0;

// ------------------------------------------------------------- 1. baseline
// no-tree-vectorize: at -O3 -march=native GCC auto-vectorises this loop, which
// would make the stage-1 baseline already SIMD and collapse the whole ladder to
// 1.0x. Pinning the baseline to scalar code is what makes the stage-2/3 numbers
// mean "what the optimisation bought", not "what the compiler happened to do".
// Same convention the SIMD assignments used for their ref_version.
__attribute__((optimize("no-tree-vectorize")))
void stencil2d_baseline(int N, const double* curr, double* next) {
  for (int i = 1; i < N - 1; ++i)
    for (int j = 1; j < N - 1; ++j)
      next[i * N + j] = W * (curr[i * N + j] + curr[(i - 1) * N + j] +
                             curr[(i + 1) * N + j] + curr[i * N + j - 1] +
                             curr[i * N + j + 1]);
}

// -------------------------------------------- 2. LICM + row ptrs + blocking
// Also pinned to scalar: stage 2 is about memory-access shape (hoisted row
// pointers, blocked j) in isolation. Vectorisation is stage 3's contribution.
// LICM only: hoist the three row base pointers so the inner loop is pointer
// increments rather than a multiply-add per access.
__attribute__((optimize("no-tree-vectorize")))
void stencil2d_licm(int N, const double* curr, double* next) {
  for (int i = 1; i < N - 1; ++i) {
    const double* up = curr + (size_t)(i - 1) * N;
    const double* mid = curr + (size_t)i * N;
    const double* dn = curr + (size_t)(i + 1) * N;
    double* out = next + (size_t)i * N;
    for (int j = 1; j < N - 1; ++j)
      out[j] = W * (mid[j] + up[j] + dn[j] + mid[j - 1] + mid[j + 1]);
  }
}

// LICM + j-blocking. Kept deliberately, as a NEGATIVE result: in 2D this is
// slower than plain LICM. A 5-point stencil already streams its three rows in
// unit stride, so there is no reuse for a j-tile to capture -- and splitting
// the j range means the i-loop is traversed once per tile, evicting the
// up/mid/dn rows between passes. Blocking only pays when the untiled working
// set genuinely overflows, which for 3 rows of doubles it does not until N is
// enormous. Compare with the 3D stencil, where the same transform wins.
__attribute__((optimize("no-tree-vectorize")))
void stencil2d_blocked(int N, const double* curr, double* next) {
  for (int jj = 1; jj < N - 1; jj += TJ) {
    const int jmax = std::min(jj + TJ, N - 1);
    for (int i = 1; i < N - 1; ++i) {
      const double* up = curr + (size_t)(i - 1) * N;
      const double* mid = curr + (size_t)i * N;
      const double* dn = curr + (size_t)(i + 1) * N;
      double* out = next + (size_t)i * N;
      for (int j = jj; j < jmax; ++j)
        out[j] = W * (mid[j] + up[j] + dn[j] + mid[j - 1] + mid[j + 1]);
    }
  }
}

// ------------------------------------------------------------ 3. AVX2 SIMD
void stencil2d_simd(int N, const double* curr, double* next) {
  const __m256d vw = _mm256_set1_pd(W);
  for (int i = 1; i < N - 1; ++i) {
    const double* up = curr + (size_t)(i - 1) * N;
    const double* mid = curr + (size_t)i * N;
    const double* dn = curr + (size_t)(i + 1) * N;
    double* out = next + (size_t)i * N;

    int j = 1;
    const int jvec_end = 1 + ((N - 2) / 4) * 4;
    for (; j < jvec_end; j += 4) {
      // Vertical neighbours: same column, adjacent rows -> same alignment.
      const __m256d c = _mm256_loadu_pd(mid + j);
      const __m256d u = _mm256_loadu_pd(up + j);
      const __m256d d = _mm256_loadu_pd(dn + j);
      // Horizontal neighbours: the same row shifted +/-1 element. These can
      // never both be aligned, which is why stencils pay an unaligned-load
      // penalty that pointwise kernels do not.
      const __m256d l = _mm256_loadu_pd(mid + j - 1);
      const __m256d r = _mm256_loadu_pd(mid + j + 1);
      __m256d s = _mm256_add_pd(_mm256_add_pd(c, u), _mm256_add_pd(d, l));
      s = _mm256_add_pd(s, r);
      _mm256_storeu_pd(out + j, _mm256_mul_pd(vw, s));
    }
    for (; j < N - 1; ++j)  // scalar tail
      out[j] = W * (mid[j] + up[j] + dn[j] + mid[j - 1] + mid[j + 1]);
  }
}

// ------------------------------------------------------------- 4. OpenMP
void stencil2d_omp(int N, const double* curr, double* next) {
  const __m256d vw = _mm256_set1_pd(W);
  // static schedule: every row costs the same, so dynamic scheduling would only
  // add overhead. Rows are contiguous, so each thread owns whole cache lines.
#pragma omp parallel for schedule(static)
  for (int i = 1; i < N - 1; ++i) {
    const double* up = curr + (size_t)(i - 1) * N;
    const double* mid = curr + (size_t)i * N;
    const double* dn = curr + (size_t)(i + 1) * N;
    double* out = next + (size_t)i * N;

    int j = 1;
    const int jvec_end = 1 + ((N - 2) / 4) * 4;
    for (; j < jvec_end; j += 4) {
      const __m256d c = _mm256_loadu_pd(mid + j);
      const __m256d u = _mm256_loadu_pd(up + j);
      const __m256d d = _mm256_loadu_pd(dn + j);
      const __m256d l = _mm256_loadu_pd(mid + j - 1);
      const __m256d r = _mm256_loadu_pd(mid + j + 1);
      __m256d s = _mm256_add_pd(_mm256_add_pd(c, u), _mm256_add_pd(d, l));
      s = _mm256_add_pd(s, r);
      _mm256_storeu_pd(out + j, _mm256_mul_pd(vw, s));
    }
    for (; j < N - 1; ++j)
      out[j] = W * (mid[j] + up[j] + dn[j] + mid[j - 1] + mid[j + 1]);
  }
}

// ----------------------------------------------------------------- driver
#ifndef TIMESTEPS
#define TIMESTEPS 20
#endif

using StencilFn = void (*)(int, const double*, double*);

// Run TIMESTEPS Jacobi sweeps, swapping buffers each step. Result ends up in
// `a`; caller supplies scratch `b`.
static void run_sweeps(StencilFn fn, int N, double* a, double* b,
                       const double* init) {
  const size_t n = (size_t)N * N;
  std::memcpy(a, init, n * sizeof(double));
  std::memcpy(b, init, n * sizeof(double));
  for (int t = 0; t < TIMESTEPS; ++t) {
    fn(N, a, b);
    std::swap(a, b);
  }
}

int main(int argc, char** argv) {
  // Size choice: 512 (fits L2) .. 4096 (far past L3). Three rows of doubles is
  // the stencil's true working set, so the transition happens when 3*N*8 bytes
  // stops fitting in L1/L2, not when the whole array does.
  const auto sizes = bench::sizes_from_args(argc, argv, {512, 1024, 2048, 4096});

  bench::Runner runner("stencil2d", "GFLOP/s", "N");
  runner.set_threads(omp_get_max_threads());

  for (long long Nl : sizes) {
    const int N = (int)Nl;
    const size_t n = (size_t)N * N;

    double* init = bench::alloc_n<double>(n);
    double* a = bench::alloc_n<double>(n);
    double* b = bench::alloc_n<double>(n);
    double* ref = bench::alloc_n<double>(n);
    bench::fill_random(init, n, 11);

    // Reference: run the baseline once, capture whichever buffer holds the
    // final state after the swaps.
    {
      double* x = bench::alloc_n<double>(n);
      double* y = bench::alloc_n<double>(n);
      std::memcpy(x, init, n * sizeof(double));
      std::memcpy(y, init, n * sizeof(double));
      double* p = x;
      double* q = y;
      for (int t = 0; t < TIMESTEPS; ++t) { stencil2d_baseline(N, p, q); std::swap(p, q); }
      std::memcpy(ref, p, n * sizeof(double));
      free(x); free(y);
    }

    // Where the answer lands depends on TIMESTEPS parity; recompute the same
    // way for each variant and compare against `ref`.
    double* result = nullptr;
    auto make_run = [&](StencilFn fn) {
      return [&, fn] {
        std::memcpy(a, init, n * sizeof(double));
        std::memcpy(b, init, n * sizeof(double));
        double* p = a;
        double* q = b;
        for (int t = 0; t < TIMESTEPS; ++t) { fn(N, p, q); std::swap(p, q); }
        result = p;
      };
    };
    // 20 sweeps of averaging: reassociation error stays tiny, but it is not
    // zero, so use a relative tolerance rather than exact equality.
    auto check = [&] { return bench::almost_equal(ref, result, n, 1e-9); };

    std::vector<bench::Variant> variants = {
      {bench::BASELINE, "naive i-j",       make_run(stencil2d_baseline), check},
      {bench::CPU_OPT,  "LICM + row pointers", make_run(stencil2d_licm),    check},
      {bench::CPU_OPT,  "LICM + j-blocked",     make_run(stencil2d_blocked), check},
      {bench::SIMD,     "AVX2 4-wide",      make_run(stencil2d_simd),     check},
      {bench::OPENMP,   "AVX2 + OpenMP",    make_run(stencil2d_omp),      check},
    };

    // 6 flops per interior point (5 adds + 1 multiply), TIMESTEPS sweeps.
    const double gflop =
        6.0 * (double)(N - 2) * (N - 2) * TIMESTEPS / 1e9;
    runner.run(N, variants, [gflop](double ms) { return gflop / (ms / 1e3); });

    free(init); free(a); free(b); free(ref);
  }
  std::printf("\ntimesteps=%d | j-tile=%d | threads=%d\n", TIMESTEPS, TJ,
              omp_get_max_threads());
  return 0;
}
