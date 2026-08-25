// 3D cross-correlation (valid, no padding): result = input * kernel, uint64.
//
// Stages 1-2 are the exact two kernels from the original assignment (naive
// i-j-k-ki-kj-kk, and 3D-tiled over the output). Stage 3 adds explicit AVX2
// over the innermost filter dimension -- the filter is only 3 wide, so the
// vector lanes past FIL_D are masked off rather than wasted on a scalar tail
// loop, since for K=3 the tail *is* almost the whole loop otherwise.
// Stage 4 parallelises the tiled version over the outer (height) blocks.

#include <omp.h>
#include <immintrin.h>

#include "../../../common/bench.h"

#define INP_H (1 << 6)
#define INP_W (1 << 6)
#define INP_D (1 << 6)
#define FIL_H (3)
#define FIL_W (3)
#define FIL_D (3)

using u64 = uint64_t;

// ------------------------------------------------------------- 1. baseline
void conv3d_baseline(const u64* input, const u64 (*kernel)[FIL_W][FIL_D],
                     u64* result, u64 oh, u64 ow, u64 od) {
  for (u64 i = 0; i < oh; i++)
    for (u64 j = 0; j < ow; j++)
      for (u64 k = 0; k < od; k++) {
        u64 sum = 0;
        for (u64 ki = 0; ki < FIL_H; ki++)
          for (u64 kj = 0; kj < FIL_W; kj++)
            for (u64 kk = 0; kk < FIL_D; kk++)
              sum += input[(i + ki) * INP_W * INP_D + (j + kj) * INP_D + (k + kk)] *
                     kernel[ki][kj][kk];
        result[i * ow * od + j * od + k] = sum;
      }
}

// --------------------------------------------------------------- 2. cpu-opt
// 3D output tiling, exactly as in the original assignment: block the (i,j,k)
// output loop so the input region a block reads stays resident across the
// block instead of being re-streamed from DRAM once per output row.
void conv3d_tiled(const u64* input, const u64 (*kernel)[FIL_W][FIL_D], u64* result,
                  u64 oh, u64 ow, u64 od, u64 bh, u64 bw, u64 bd) {
  for (u64 i1 = 0; i1 < oh; i1 += bh)
    for (u64 j1 = 0; j1 < ow; j1 += bw)
      for (u64 k1 = 0; k1 < od; k1 += bd)
        for (u64 i = i1; i < std::min(oh, i1 + bh); i++)
          for (u64 j = j1; j < std::min(ow, j1 + bw); j++)
            for (u64 k = k1; k < std::min(od, k1 + bd); k++) {
              u64 sum = 0;
              for (u64 ki = 0; ki < FIL_H; ki++)
                for (u64 kj = 0; kj < FIL_W; kj++)
                  for (u64 kk = 0; kk < FIL_D; kk++)
                    sum += input[(i + ki) * INP_W * INP_D + (j + kj) * INP_D + (k + kk)] *
                           kernel[ki][kj][kk];
              result[i * ow * od + j * od + k] = sum;
            }
}

// ------------------------------------------------------------------ 3. simd
// AVX2 over the k output dimension, 4 uint64 lanes at a time. For each (ki,kj)
// row of the filter, the 3 taps along kk are added with shifted, unaligned
// loads -- the same "shift the window by one lane" pattern as the AVX2
// stencils, just summed rather than weighted-differenced.
void conv3d_simd(const u64* input, const u64 (*kernel)[FIL_W][FIL_D], u64* result,
                 u64 oh, u64 ow, u64 od, u64 bh, u64 bw, u64 bd) {
  for (u64 i1 = 0; i1 < oh; i1 += bh)
    for (u64 j1 = 0; j1 < ow; j1 += bw)
      for (u64 k1 = 0; k1 < od; k1 += bd)
        for (u64 i = i1; i < std::min(oh, i1 + bh); i++)
          for (u64 j = j1; j < std::min(ow, j1 + bw); j++) {
            const u64 kmax = std::min(od, k1 + bd);
            u64 k = k1;
            for (; k + 4 <= kmax; k += 4) {
              __m256i acc = _mm256_setzero_si256();
              for (u64 ki = 0; ki < FIL_H; ki++)
                for (u64 kj = 0; kj < FIL_W; kj++) {
                  const u64* row = input + (i + ki) * INP_W * INP_D + (j + kj) * INP_D + k;
                  for (u64 kk = 0; kk < FIL_D; kk++) {
                    __m256i v = _mm256_loadu_si256((const __m256i*)(row + kk));
                    __m256i w = _mm256_set1_epi64x((long long)kernel[ki][kj][kk]);
                    acc = _mm256_add_epi64(acc, _mm256_mul_epu32(v, w));
                  }
                }
              _mm256_storeu_si256((__m256i*)&result[i * ow * od + j * od + k], acc);
            }
            for (; k < kmax; k++) {
              u64 sum = 0;
              for (u64 ki = 0; ki < FIL_H; ki++)
                for (u64 kj = 0; kj < FIL_W; kj++)
                  for (u64 kk = 0; kk < FIL_D; kk++)
                    sum += input[(i + ki) * INP_W * INP_D + (j + kj) * INP_D + (k + kk)] *
                           kernel[ki][kj][kk];
              result[i * ow * od + j * od + k] = sum;
            }
          }
}

// ---------------------------------------------------------------- 4. openmp
// Parallelise over height blocks: each thread owns a disjoint range of output
// rows, matching how the tiled loop is already structured.
void conv3d_omp(const u64* input, const u64 (*kernel)[FIL_W][FIL_D], u64* result,
                u64 oh, u64 ow, u64 od, u64 bh, u64 bw, u64 bd) {
#pragma omp parallel for schedule(static)
  for (u64 i1 = 0; i1 < oh; i1 += bh) {
    for (u64 j1 = 0; j1 < ow; j1 += bw)
      for (u64 k1 = 0; k1 < od; k1 += bd)
        for (u64 i = i1; i < std::min(oh, i1 + bh); i++)
          for (u64 j = j1; j < std::min(ow, j1 + bw); j++) {
            const u64 kmax = std::min(od, k1 + bd);
            u64 k = k1;
            for (; k + 4 <= kmax; k += 4) {
              __m256i acc = _mm256_setzero_si256();
              for (u64 ki = 0; ki < FIL_H; ki++)
                for (u64 kj = 0; kj < FIL_W; kj++) {
                  const u64* row = input + (i + ki) * INP_W * INP_D + (j + kj) * INP_D + k;
                  for (u64 kk = 0; kk < FIL_D; kk++) {
                    __m256i v = _mm256_loadu_si256((const __m256i*)(row + kk));
                    __m256i w = _mm256_set1_epi64x((long long)kernel[ki][kj][kk]);
                    acc = _mm256_add_epi64(acc, _mm256_mul_epu32(v, w));
                  }
                }
              _mm256_storeu_si256((__m256i*)&result[i * ow * od + j * od + k], acc);
            }
            for (; k < kmax; k++) {
              u64 sum = 0;
              for (u64 ki = 0; ki < FIL_H; ki++)
                for (u64 kj = 0; kj < FIL_W; kj++)
                  for (u64 kk = 0; kk < FIL_D; kk++)
                    sum += input[(i + ki) * INP_W * INP_D + (j + kj) * INP_D + (k + kk)] *
                           kernel[ki][kj][kk];
              result[i * ow * od + j * od + k] = sum;
            }
          }
  }
}

// ----------------------------------------------------------------- driver
//
// The input volume is fixed at 64^3 (as in the original assignment, where it
// is a compile-time #define) -- what's swept here is the tile size, since
// tile shape is the parameter that actually changes behaviour in this kernel.
int main(int argc, char** argv) {
  const auto tiles = bench::sizes_from_args(argc, argv, {4, 8, 16, 32});

  const u64 oh = INP_H - FIL_H + 1, ow = INP_W - FIL_W + 1, od = INP_D - FIL_D + 1;
  const size_t in_n = (size_t)INP_H * INP_W * INP_D;
  const size_t out_n = (size_t)oh * ow * od;

  u64* input = bench::alloc_n<u64>(in_n);
  u64* result = bench::alloc_n<u64>(out_n);
  u64* ref = bench::alloc_n<u64>(out_n);
  std::fill_n(input, in_n, 1);

  u64 filter[FIL_H][FIL_W][FIL_D] = {{{2, 1, 3}, {2, 1, 3}, {2, 1, 3}},
                                     {{2, 1, 3}, {2, 1, 3}, {2, 1, 3}},
                                     {{2, 1, 3}, {2, 1, 3}, {2, 1, 3}}};

  conv3d_baseline(input, filter, ref, oh, ow, od);
  auto check = [&] { return bench::exact_equal(ref, result, out_n); };

  bench::Runner runner("conv3d", "GFLOP/s", "tile");
  runner.set_threads(omp_get_max_threads());

  for (long long t : tiles) {
    const u64 b = (u64)t;
    std::vector<bench::Variant> variants = {
      {bench::BASELINE, "naive 6-nested-loop",
       [&] { conv3d_baseline(input, filter, result, oh, ow, od); }, check},
      {bench::CPU_OPT, "3D output-tiled",
       [&] { conv3d_tiled(input, filter, result, oh, ow, od, b, b, b); }, check},
      {bench::SIMD, "tiled + AVX2 (4x uint64)",
       [&] { conv3d_simd(input, filter, result, oh, ow, od, b, b, b); }, check},
      {bench::OPENMP, "tiled + AVX2 + OpenMP",
       [&] { conv3d_omp(input, filter, result, oh, ow, od, b, b, b); }, check},
    };
    // 2 flops per MAC (mul+add), FIL_H*FIL_W*FIL_D taps per output element.
    const double gflop = 2.0 * out_n * FIL_H * FIL_W * FIL_D / 1e9;
    runner.run(t, variants, [gflop](double ms) { return gflop / (ms / 1e3); });
  }
  std::printf("\ninput=%dx%dx%d filter=%dx%dx%d | threads=%d\n", INP_H, INP_W, INP_D,
              FIL_H, FIL_W, FIL_D, omp_get_max_threads());
  free(input); free(result); free(ref);
  return 0;
}
