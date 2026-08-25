#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits.h>
#include <x86intrin.h>
#include <cassert>
using std::cout;
using std::endl;

using std::chrono::duration_cast;
using HR = std::chrono::high_resolution_clock;
using HRTimer = HR::time_point;
using std::chrono::microseconds;
using std::chrono::milliseconds;

const uint32_t NX = 128;
const uint32_t NY = 128;
const uint32_t NZ = 128;
const uint64_t TOTAL_SIZE = (NX * NY * NZ);

const uint32_t N_ITERATIONS = 100;
const uint64_t INITIAL_VAL = 1000000;


__attribute__((optimize("no-tree-vectorize")))
void scalar_3d_gradient(const uint64_t* A, uint64_t* B) {
  const uint64_t stride_i = (NY * NZ);
  for (int i = 1; i < NX - 1; ++i) {
    for (int j = 0; j < NY; ++j) {
      for (int k = 0; k < NZ; ++k) {
        uint64_t base_idx = (i * NY * NZ) + j * NZ + k;
        // A[i+1, j, k]
        int A_right = A[base_idx + stride_i];
        // A[i-1, j, k]
        int A_left = A[base_idx - stride_i];
        B[base_idx] = A_right - A_left;
      }
    }
  }
}

void sse4_3d_gradient(const uint64_t* __restrict__ A, uint64_t* __restrict__  B){
  A = static_cast<uint64_t*>(__builtin_assume_aligned(A, 32));
  B = static_cast<uint64_t*>(__builtin_assume_aligned(B, 32));
  const uint64_t stride_i = (NY * NZ);
  for (int i = 1; i < NX - 1; ++i) {
    const int64_t base_i = i * stride_i; 
    for (int j = 0; j < NY; ++j) {
        const uint64_t base_idx = base_i + (j * NZ);
      for (int k = 0; k < NZ; k = k+2) {
        // A[i+1, j, k]
        __m128i A_r = _mm_load_si128((__m128i*)&A[base_idx+stride_i+k]);
        // A[i-1, j, k]
        __m128i A_l = _mm_load_si128((__m128i*)&A[base_idx-stride_i+k]);
        __m128i t = _mm_sub_epi64(A_r,A_l);
        _mm_stream_si128(reinterpret_cast<__m128i*>(&B[base_idx+k]),t);
      }
    }
  }
  _mm_sfence();
}

void avx2_3d_gradient(const uint64_t* __restrict__ A, uint64_t* __restrict__  B){
  A = static_cast<uint64_t*>(__builtin_assume_aligned(A, 32));
  B = static_cast<uint64_t*>(__builtin_assume_aligned(B, 32));
  const uint64_t stride_i = (NY * NZ);
  for (int i = 1; i < NX - 1; ++i) {
    const uint64_t base_i = i * stride_i; 
    for (int j = 0; j < NY; ++j) {
        const uint64_t base_idx = base_i + (j * NZ);
      for (int k = 0; k < NZ; k = k+4) {
        // A[i+1, j, k]
        __m256i A_r = _mm256_load_si256((__m256i*)&A[base_idx+stride_i+k]);
        // A[i-1, j, k]
        __m256i A_l = _mm256_load_si256((__m256i*)&A[base_idx-stride_i+k]);
        __m256i t = _mm256_sub_epi64(A_r,A_l);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(&B[base_idx+k]),t);
      }
    }
  }
  _mm_sfence();
}

long compute_checksum(const uint64_t* grid) {
  uint64_t sum = 0;
  for (int i = 1; i < (NX - 1); i++) {
    for (int j = 0; j < NY; j++) {
      for (int k = 0; k < NZ; k++) {
        sum += grid[i * NY * NZ + j * NZ + k];
      }
    }
  }
  return sum;
}

int main() {
  auto* i_grid = static_cast<uint64_t*>(aligned_alloc(32, TOTAL_SIZE * sizeof(uint64_t)));;
   for (int i = 0; i < NX; i++) {
    for (int j = 0; j < NY; j++) {
      for (int k = 0; k < NZ; k++) {
        i_grid[i*NY*NZ+j*NZ+k] = (INITIAL_VAL + i +
                                  2 * j + 3 * k);
      }
    }
  }

  auto* o_grid = static_cast<uint64_t*>(aligned_alloc(32, TOTAL_SIZE * sizeof(uint64_t)));;
  std::fill_n(o_grid, TOTAL_SIZE, 0);

  auto start = HR::now();
  for (int iter = 0; iter < N_ITERATIONS; ++iter) {
    scalar_3d_gradient(i_grid, o_grid);
  }
  auto end = HR::now();
  auto duration = duration_cast<milliseconds>(end - start).count();
  cout << "Scalar kernel time (ms): " << duration << "\n";

  // Compare checksum with vector versions
  uint64_t scalar_checksum = compute_checksum(o_grid);
  cout << "Checksum: " << scalar_checksum << "\n";
  
  std::fill_n(o_grid, TOTAL_SIZE, 0);
  start = HR::now();
  for (int iter = 0; iter < N_ITERATIONS; ++iter) {
    sse4_3d_gradient(i_grid, o_grid);
  }
  end = HR::now();
  auto sse4_duration = duration_cast<milliseconds>(end - start).count();
  uint64_t sse4_checksum = compute_checksum(o_grid);
  assert(scalar_checksum == sse4_checksum || printf("SSE4 result is wrong \n"));
  cout << "SSE4 kernel time (ms): " << sse4_duration << "\n";
  
  
  std::fill_n(o_grid, TOTAL_SIZE, 0);
  start = HR::now();
  for (int iter = 0; iter < N_ITERATIONS; ++iter) {
    avx2_3d_gradient(i_grid, o_grid);
  }
  end = HR::now();
  auto avx2_duration = duration_cast<milliseconds>(end - start).count();
  uint64_t avx2_checksum = compute_checksum(o_grid);
  assert(scalar_checksum == avx2_checksum || printf("AVX2 result is wrong \n"));
  cout << "AVX2 kernel time (ms): " << avx2_duration << "\n";

  

  delete[] i_grid;
  delete[] o_grid;

  return EXIT_SUCCESS;
}
