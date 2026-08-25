// 2D cross-correlation (valid, no padding): result = input * kernel, uint64.
// Companion to conv3d_cpu.cpp -- same technique ladder, one dimension down,
// so the two can be compared directly. Not in the original assignment (which
// only did 3D on CPU); built to the same conventions: same tiling scheme,
// same AVX2-over-output-row approach as conv3d's k-loop.

#include <omp.h>
#include <immintrin.h>

#include "../../../common/bench.h"

#define INP_H (1 << 10)
#define INP_W (1 << 10)
#define FIL_H (3)
#define FIL_W (3)

using u64 = uint64_t;

// ------------------------------------------------------------- 1. baseline
void conv2d_baseline(const u64* input, const u64 (*kernel)[FIL_W], u64* result,
                     u64 oh, u64 ow) {
  for (u64 i = 0; i < oh; i++)
    for (u64 j = 0; j < ow; j++) {
      u64 sum = 0;
      for (u64 ki = 0; ki < FIL_H; ki++)
        for (u64 kj = 0; kj < FIL_W; kj++)
          sum += input[(i + ki) * INP_W + (j + kj)] * kernel[ki][kj];
      result[i * ow + j] = sum;
    }
}

// --------------------------------------------------------------- 2. cpu-opt
void conv2d_tiled(const u64* input, const u64 (*kernel)[FIL_W], u64* result,
                  u64 oh, u64 ow, u64 bh, u64 bw) {
  for (u64 i1 = 0; i1 < oh; i1 += bh)
    for (u64 j1 = 0; j1 < ow; j1 += bw)
      for (u64 i = i1; i < std::min(oh, i1 + bh); i++)
        for (u64 j = j1; j < std::min(ow, j1 + bw); j++) {
          u64 sum = 0;
          for (u64 ki = 0; ki < FIL_H; ki++)
            for (u64 kj = 0; kj < FIL_W; kj++)
              sum += input[(i + ki) * INP_W + (j + kj)] * kernel[ki][kj];
          result[i * ow + j] = sum;
        }
}

// ------------------------------------------------------------------ 3. simd
void conv2d_simd(const u64* input, const u64 (*kernel)[FIL_W], u64* result,
                 u64 oh, u64 ow, u64 bh, u64 bw) {
  for (u64 i1 = 0; i1 < oh; i1 += bh)
    for (u64 j1 = 0; j1 < ow; j1 += bw)
      for (u64 i = i1; i < std::min(oh, i1 + bh); i++) {
        const u64 jmax = std::min(ow, j1 + bw);
        u64 j = j1;
        for (; j + 4 <= jmax; j += 4) {
          __m256i acc = _mm256_setzero_si256();
          for (u64 ki = 0; ki < FIL_H; ki++) {
            const u64* row = input + (i + ki) * INP_W + j;
            for (u64 kj = 0; kj < FIL_W; kj++) {
              __m256i v = _mm256_loadu_si256((const __m256i*)(row + kj));
              __m256i w = _mm256_set1_epi64x((long long)kernel[ki][kj]);
              acc = _mm256_add_epi64(acc, _mm256_mul_epu32(v, w));
            }
          }
          _mm256_storeu_si256((__m256i*)&result[i * ow + j], acc);
        }
        for (; j < jmax; j++) {
          u64 sum = 0;
          for (u64 ki = 0; ki < FIL_H; ki++)
            for (u64 kj = 0; kj < FIL_W; kj++)
              sum += input[(i + ki) * INP_W + (j + kj)] * kernel[ki][kj];
          result[i * ow + j] = sum;
        }
      }
}

// ---------------------------------------------------------------- 4. openmp
void conv2d_omp(const u64* input, const u64 (*kernel)[FIL_W], u64* result, u64 oh,
                u64 ow, u64 bh, u64 bw) {
#pragma omp parallel for schedule(static)
  for (u64 i1 = 0; i1 < oh; i1 += bh) {
    for (u64 j1 = 0; j1 < ow; j1 += bw)
      for (u64 i = i1; i < std::min(oh, i1 + bh); i++) {
        const u64 jmax = std::min(ow, j1 + bw);
        u64 j = j1;
        for (; j + 4 <= jmax; j += 4) {
          __m256i acc = _mm256_setzero_si256();
          for (u64 ki = 0; ki < FIL_H; ki++) {
            const u64* row = input + (i + ki) * INP_W + j;
            for (u64 kj = 0; kj < FIL_W; kj++) {
              __m256i v = _mm256_loadu_si256((const __m256i*)(row + kj));
              __m256i w = _mm256_set1_epi64x((long long)kernel[ki][kj]);
              acc = _mm256_add_epi64(acc, _mm256_mul_epu32(v, w));
            }
          }
          _mm256_storeu_si256((__m256i*)&result[i * ow + j], acc);
        }
        for (; j < jmax; j++) {
          u64 sum = 0;
          for (u64 ki = 0; ki < FIL_H; ki++)
            for (u64 kj = 0; kj < FIL_W; kj++)
              sum += input[(i + ki) * INP_W + (j + kj)] * kernel[ki][kj];
          result[i * ow + j] = sum;
        }
      }
  }
}

// ----------------------------------------------------------------- driver
int main(int argc, char** argv) {
  const auto tiles = bench::sizes_from_args(argc, argv, {8, 16, 32, 64});

  const u64 oh = INP_H - FIL_H + 1, ow = INP_W - FIL_W + 1;
  const size_t in_n = (size_t)INP_H * INP_W;
  const size_t out_n = (size_t)oh * ow;

  u64* input = bench::alloc_n<u64>(in_n);
  u64* result = bench::alloc_n<u64>(out_n);
  u64* ref = bench::alloc_n<u64>(out_n);
  std::fill_n(input, in_n, 1);

  u64 filter[FIL_H][FIL_W] = {{2, 1, 3}, {2, 1, 3}, {2, 1, 3}};

  conv2d_baseline(input, filter, ref, oh, ow);
  auto check = [&] { return bench::exact_equal(ref, result, out_n); };

  bench::Runner runner("conv2d", "GFLOP/s", "tile");
  runner.set_threads(omp_get_max_threads());

  for (long long t : tiles) {
    const u64 b = (u64)t;
    std::vector<bench::Variant> variants = {
      {bench::BASELINE, "naive 4-nested-loop",
       [&] { conv2d_baseline(input, filter, result, oh, ow); }, check},
      {bench::CPU_OPT, "2D output-tiled",
       [&] { conv2d_tiled(input, filter, result, oh, ow, b, b); }, check},
      {bench::SIMD, "tiled + AVX2 (4x uint64)",
       [&] { conv2d_simd(input, filter, result, oh, ow, b, b); }, check},
      {bench::OPENMP, "tiled + AVX2 + OpenMP",
       [&] { conv2d_omp(input, filter, result, oh, ow, b, b); }, check},
    };
    const double gflop = 2.0 * out_n * FIL_H * FIL_W / 1e9;
    runner.run(t, variants, [gflop](double ms) { return gflop / (ms / 1e3); });
  }
  std::printf("\ninput=%dx%d filter=%dx%d | threads=%d\n", INP_H, INP_W, FIL_H, FIL_W,
              omp_get_max_threads());
  free(input); free(result); free(ref);
  return 0;
}
