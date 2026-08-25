#include <cassert>
#include <chrono>
#include <cstdlib>
#include <cuda.h>
#include <iostream>
#include <numeric>
#include <cmath>
#include <limits>

using std::cout;
using std::endl;
using std::chrono::duration_cast;
using HR = std::chrono::high_resolution_clock;
using std::chrono::microseconds;

#define cudaCheckError(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char* file, int line, bool abort = true) {
    if (code != cudaSuccess) {
        fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
        if (abort) exit(code);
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
#ifndef DIM
#define DIM 64
#endif

const uint64_t N = DIM;

__global__ void warmup_kernel() {}

__global__ void shmem_kernel(const double* __restrict__ in, double* __restrict__ out) {
  int i = blockDim.x*blockIdx.x + threadIdx.x;
  int j = blockDim.y*blockIdx.y + threadIdx.y;
  int k = blockDim.z*blockIdx.z + threadIdx.z;

  int local_i = threadIdx.x + 1;
  int local_j = threadIdx.y + 1;
  int local_k = threadIdx.z + 1;

  __shared__ double tile[tile_x+2][tile_y+2][tile_z+2];

  uint64_t base = (uint64_t)k*N*N + (uint64_t)i*N + j;

  if(i < N && j < N && k < N)
    tile[local_i][local_j][local_k] = in[base];
  else
    tile[local_i][local_j][local_k] = 0.0;

  if(threadIdx.x == 0)
    tile[0][local_j][local_k] = (i > 0 && j < N && k < N) ? in[base - N]: 0.0;

  if(threadIdx.x == tile_x - 1)
    tile[tile_x+1][local_j][local_k] = (i < N-1 && j < N && k < N) ? in[base + N]: 0.0;

  if(threadIdx.y == 0)
    tile[local_i][0][local_k] = (j > 0 && i < N && k < N) ? in[base - 1]: 0.0;

  if(threadIdx.y == tile_y - 1)
    tile[local_i][tile_y+1][local_k] = (j < N-1 && i < N && k < N) ? in[base + 1]: 0.0;

  if(threadIdx.z == 0)
    tile[local_i][local_j][0] = (k > 0 && i < N && j < N) ? in[base - (N*N)] : 0.0;

  if(threadIdx.z == tile_z - 1)
    tile[local_i][local_j][tile_z+1] = (k < N-1 && i < N && j < N) ? in[base + (N*N)] : 0.0;

  __syncthreads();

  if(i<=0 || j<=0 || k<=0 || i>=N-1 || j>=N-1 || k>=N-1)
    return;

  out[base] = 0.8 * ( tile[local_i-1][local_j][local_k] + tile[local_i+1][local_j][local_k] +
                      tile[local_i][local_j-1][local_k] + tile[local_i][local_j+1][local_k] +
                      tile[local_i][local_j][local_k-1] + tile[local_i][local_j][local_k+1] );
}


bool check_result(const double* w_ref, const double* w_opt) {
    double maxdiff = 0.0;
    int numdiffs = 0;
    auto T = std::numeric_limits<double>::epsilon();

    for (uint64_t i = 0; i < N; i++){
        for (uint64_t j = 0; j < N; j++){
            for (uint64_t k = 0; k < N; k++) {
                double d = w_ref[i + j * N + k * N * N ] - w_opt[i + j * N + k * N * N ];
                if (std::fabs(d) > T) {
                    numdiffs++;
                    if (d > maxdiff) maxdiff = d;
                }
            }
        }
      }

    if (numdiffs > 0) {
        cout << numdiffs << " Diffs found over THRESHOLD " << T
             << "; Max Diff = " << maxdiff << endl;
        return false;
    }

    cout << "No differences found between base and test versions\n";
    return true;
}

void stencil(const double* in, double* out) {
    for (uint64_t i = 1; i < N - 1; i++)
        for (uint64_t j = 1; j < N - 1; j++)
            for (uint64_t k = 1; k < N - 1; k++)
                out[i * N * N + j * N + k] =
                    0.8 * ( in[(i - 1) * N * N + j * N + k] +
                            in[(i + 1) * N * N + j * N + k] +
                            in[i * N * N + (j - 1) * N + k] +
                            in[i * N * N + (j + 1) * N + k] +
                            in[i * N * N + j * N + (k - 1)] +
                            in[i * N * N + j * N + (k + 1)] );
}

int main() {
    uint64_t NUM_ELEMS = N * N * N;
    uint64_t SIZE_BYTES = NUM_ELEMS * sizeof(double);

    double* h_in = new double[NUM_ELEMS];
    double* h_out_cpu = new double[NUM_ELEMS];
    double* h_out_gpu = new double[NUM_ELEMS];

    srand(42);
    for (uint64_t i = 0; i < NUM_ELEMS; i++)
        h_in[i] = (double)rand();

    std::fill_n(h_out_cpu, NUM_ELEMS, 0.0);
    std::fill_n(h_out_gpu, NUM_ELEMS, 0.0);

    auto cpu_s = HR::now();
    stencil(h_in, h_out_cpu);
    auto cpu_e = HR::now();
    cout << "Stencil time on CPU: "<< duration_cast<microseconds>(cpu_e - cpu_s).count()<< " us\n";

    warmup_kernel<<<1, 1>>>();
    cudaCheckError(cudaDeviceSynchronize());

    dim3 block(tile_x, tile_y, tile_z);
    dim3 grid((N + tile_x - 1) / tile_x, (N + tile_y - 1) / tile_y, (N + tile_z - 1) / tile_z);

    double *in = nullptr;
    double *out = nullptr;
    cudaEvent_t start_m, end_m, start, end;
    cudaCheckError(cudaEventCreate(&start));
    cudaCheckError(cudaEventCreate(&end));
    cudaCheckError(cudaEventCreate(&start_m));
    cudaCheckError(cudaEventCreate(&end_m));

    cudaCheckError(cudaEventRecord(start_m));
    cudaCheckError(cudaMalloc(&in,SIZE_BYTES));
    cudaCheckError(cudaMalloc(&out,SIZE_BYTES));
    cudaCheckError(cudaMemset(out, 0, SIZE_BYTES));
    cudaCheckError(cudaMemcpy(in, h_in, SIZE_BYTES, cudaMemcpyHostToDevice));
    cudaCheckError(cudaEventRecord(start));
    shmem_kernel<<<grid,block>>>(in, out);
    cudaCheckError(cudaGetLastError());
    cudaCheckError(cudaEventRecord(end));
    cudaCheckError(cudaEventSynchronize(end));
    
    float kernel_time = 0.0f;
    cudaCheckError(cudaEventElapsedTime(&kernel_time, start, end));
    cudaCheckError(cudaMemcpy(h_out_gpu, out, SIZE_BYTES, cudaMemcpyDeviceToHost));
    cudaCheckError(cudaEventRecord(end_m)); 
    cudaCheckError(cudaEventSynchronize(end_m));
    
    float overall_time = 0.0f; 
    cudaCheckError(cudaEventElapsedTime(&overall_time, start_m, end_m)); 

    check_result(h_out_cpu, h_out_gpu);

    cout << "SHMEM-KERNEL time: " << kernel_time * 1000.0f << " us\n";
    cout << "Overall time: " << overall_time * 1000.0f << " us\n";

    cudaFree(in);
    cudaFree(out);
    return 0;
}
