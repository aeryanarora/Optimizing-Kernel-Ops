#include <cassert>
#include <chrono>
#include <cstdlib>
#include <cuda.h>
#include <iostream>
#include <numeric>
using std::cout;
using std::cerr;
using std::endl;
using std::chrono::duration_cast;
using HR = std::chrono::high_resolution_clock;
using HRTimer = HR::time_point;
using std::chrono::microseconds;
using std::chrono::milliseconds;


#define cudaCheckError(ans)                                                    \
  { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char* file, int line,
                      bool abort = true) {
  if (code != cudaSuccess) {
    fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file,
            line);
    if (abort)
      exit(code);
  }
}

#ifndef tile_x
#define tile_x 8
#endif
#ifndef tile_y
#define tile_y 8
#endif
#ifndef tile_z
#define tile_z 8
#endif
#ifndef U
#define U 2
#endif
#ifndef DIM
#define DIM 64
#endif

const uint64_t N = DIM; 
__global__ void warmup_kernel(){}

__global__ void unrolled_kernel(const double* __restrict__ in, double* __restrict__ out) {
  int page = blockDim.z * blockIdx.z + threadIdx.z;
  int row  = blockDim.y * blockIdx.y + threadIdx.y;
  int col0 = (blockDim.x * blockIdx.x + threadIdx.x) * U;

  int tx = threadIdx.x;
  int ty = threadIdx.y;
  int tz = threadIdx.z;

  int sx = tx * U + 1;
  int sy = ty + 1;
  int sz = tz + 1;

  __shared__ double tile[tile_z + 2][tile_y + 2][tile_x * U + 2];

  #pragma unroll
  for (int u = 0; u < U; u++) {
    int col_u = col0 + u;
    if (col_u < N && row < N && page < N)
      tile[sz][sy][sx + u] = in[page * N * N + row * N + col_u];
    else
      tile[sz][sy][sx + u] = 0.0;
  }

  if (tx == 0) {
    if (col0 - 1 >= 0 && row < N && page < N)
      tile[sz][sy][0] = in[page * N * N + row * N + (col0 - 1)];
    else
      tile[sz][sy][0] = 0.0;
  }

  if (tx == tile_x - 1) {
    if (col0 + U < N && row < N && page < N)
      tile[sz][sy][tile_x * U + 1] = in[page * N * N + row * N + (col0 + U)];
    else
      tile[sz][sy][tile_x * U + 1] = 0.0;
  }

  if (ty == 0) {
    #pragma unroll
    for (int u = 0; u < U; u++) {
      int col_u = col0 + u;
      if (row - 1 >= 0 && col_u < N && page < N)
        tile[sz][0][sx + u] = in[page * N * N + (row - 1) * N + col_u];
      else
        tile[sz][0][sx + u] = 0.0;
    }
  }

  if (ty == tile_y - 1) {
    #pragma unroll
    for (int u = 0; u < U; u++) {
      int col_u = col0 + u;
      if (row + 1 < N && col_u < N && page < N)
        tile[sz][tile_y + 1][sx + u] = in[page * N * N + (row + 1) * N + col_u];
      else
        tile[sz][tile_y + 1][sx + u] = 0.0;
    }
  }

  if (tz == 0) {
    #pragma unroll
    for (int u = 0; u < U; u++) {
      int col_u = col0 + u;
      if (page - 1 >= 0 && col_u < N && row < N)
        tile[0][sy][sx + u] = in[(page - 1) * N * N + row * N + col_u];
      else
        tile[0][sy][sx + u] = 0.0;
    }
  }

  if (tz == tile_z - 1) {
    #pragma unroll
    for (int u = 0; u < U; u++) {
      int col_u = col0 + u;
      if (page + 1 < N && col_u < N && row < N)
        tile[tile_z + 1][sy][sx + u] = in[(page + 1) * N * N + row * N + col_u];
      else
        tile[tile_z + 1][sy][sx + u] = 0.0;
    }
  }

  __syncthreads();

  if (page <= 0 || page >= N - 1 || row <= 0 || row >= N - 1) return;

  #pragma unroll
  for (int u = 0; u < U; u++) {
    int col_u = col0 + u;
    if (col_u <= 0 || col_u >= N - 1) continue;

    int smem_idx = sx + u;

    double left = tile[sz][sy][smem_idx - 1];
    double right = tile[sz][sy][smem_idx + 1];
    double up = tile[sz][sy - 1][smem_idx];
    double down = tile[sz][sy + 1][smem_idx];
    double front = tile[sz - 1][sy][smem_idx];
    double back = tile[sz + 1][sy][smem_idx];

    int base = page * N * N + row * N + col_u;
    out[base] = 0.8 * (left + right + up + down + front + back);
  }
}


__host__ bool check_result(const double* w_ref, const double* w_opt) {
  double maxdiff = 0.0;
  int numdiffs = 0;
  auto THRESHOLD = std::numeric_limits<double>::epsilon();
  for (uint64_t i = 0; i < N; i++) {
    for (uint64_t j = 0; j < N; j++) {
      for (uint64_t k = 0; k < N; k++) {
        double this_diff =
            w_ref[i + N * j + N * N * k] - w_opt[i + N * j + N * N * k];
        if (std::fabs(this_diff) > THRESHOLD) {
          numdiffs++;
          if (this_diff > maxdiff) {
            maxdiff = this_diff;
          }
        }
      }
    }
  }
  if (numdiffs > 0) {
    cout << numdiffs << " Diffs found over THRESHOLD " << THRESHOLD
         << "; Max Diff = " << maxdiff << endl;
    return false;
  } else {
    cout << "No differences found between base and test versions\n";
    return true;
  }
}

__host__ void stencil(const double* in, double* out) {
  for (uint64_t i = 1; i < (N - 1); i++) {
    for (uint64_t j = 1; j < (N - 1); j++) {
      for (uint64_t k = 1; k < (N - 1); k++) {
        out[i * N * N + j * N + k] =
            0.8 *
            (in[(i - 1) * N * N + j * N + k] + in[(i + 1) * N * N + j * N + k] +
             in[i * N * N + (j - 1) * N + k] + in[i * N * N + (j + 1) * N + k] +
             in[i * N * N + j * N + (k - 1)] + in[i * N * N + j * N + (k + 1)]);
      }
    }
  }
}

int main(){
    uint64_t NUM_ELEMS = (N * N * N);
    uint64_t SIZE_BYTES = NUM_ELEMS * sizeof(double);

    double* h_in = nullptr;
    double* h_out_cpu = nullptr;
    double* h_out_gpu = nullptr;

    cudaCheckError(cudaHostAlloc((void**)&h_in, SIZE_BYTES, cudaHostAllocDefault));
    cudaCheckError(cudaHostAlloc((void**)&h_out_cpu, SIZE_BYTES, cudaHostAllocDefault));
    cudaCheckError(cudaHostAlloc((void**)&h_out_gpu, SIZE_BYTES, cudaHostAllocDefault));

    srand(42);
    for (uint64_t i = 0; i < NUM_ELEMS; i++) {
      h_in[i] = static_cast<double>(rand());
    }

    std::fill_n(h_out_cpu, NUM_ELEMS, 0.0);
    std::fill_n(h_out_gpu, NUM_ELEMS, 0.0);

    auto cpu_start = HR::now();
    stencil(h_in, h_out_cpu);
    auto cpu_end = HR::now();
    auto duration = duration_cast<microseconds>(cpu_end - cpu_start).count();
    cout <<  "Stencil time on CPU: " << duration << " us\n";

    warmup_kernel<<<1,1>>>();
    cudaDeviceSynchronize();

    dim3 grid((N + tile_x * U - 1)/(tile_x * U), (N + tile_y - 1)/tile_y, (N + tile_z - 1)/tile_z);

    dim3 block(tile_x, tile_y, tile_z);

    double* in = nullptr;
    double* out = nullptr;

    cudaEvent_t start, end, start_m, end_m;
    cudaCheckError(cudaEventCreate(&start));
    cudaCheckError(cudaEventCreate(&end));
    cudaCheckError(cudaEventCreate(&start_m));
    cudaCheckError(cudaEventCreate(&end_m));

    cudaCheckError(cudaEventRecord(start_m));

    cudaCheckError(cudaMalloc(&in, SIZE_BYTES));
    cudaCheckError(cudaMalloc(&out, SIZE_BYTES));
    cudaCheckError(cudaMemset(out, 0, SIZE_BYTES));

    cudaCheckError(cudaMemcpy(in, h_in, SIZE_BYTES, cudaMemcpyHostToDevice));

    cudaCheckError(cudaEventRecord(start));
    unrolled_kernel<<<grid, block>>>(in, out);
    cudaCheckError(cudaEventRecord(end));
    cudaCheckError(cudaEventSynchronize(end));

    float kernel_time = 0.0f;
    cudaCheckError(cudaEventElapsedTime(&kernel_time, start, end));

    cudaCheckError(cudaMemcpy(h_out_gpu, out, SIZE_BYTES, cudaMemcpyDeviceToHost));
    cudaCheckError(cudaEventRecord(end_m));
    cudaCheckError(cudaEventSynchronize(end_m));

    float overall_time = 0.0f;
    cudaCheckError(cudaEventElapsedTime(&overall_time, start_m, end_m));

    assert(check_result(h_out_cpu, h_out_gpu) || printf("ERROR IN PINNED-KERNEL \n"));
    cout << " PINNED-KERNEL time: " << kernel_time * 1000.0f << " us\n";
    cout << "Overall time: " << overall_time * 1000.0f << "us\n";

    cudaCheckError(cudaFree(in));
    cudaCheckError(cudaFree(out));

    cudaCheckError(cudaFreeHost(h_in));
    cudaCheckError(cudaFreeHost(h_out_cpu));
    cudaCheckError(cudaFreeHost(h_out_gpu));

    return EXIT_SUCCESS;
}
