#include <cassert>
#include <chrono>
#include <cstdlib>
#include <cuda.h>
#include <iostream>
#include <numeric>
#include <cmath>
#include <limits>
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

#ifndef DIM
#define DIM 64
#endif

const uint64_t N = DIM; 

__global__ void warmup_kernel(){}

__global__ void naive_kernel(const double* __restrict__ in, double* __restrict__ out) {
  int i = blockDim.x*blockIdx.x + threadIdx.x;
  int j = blockDim.y*blockIdx.y + threadIdx.y;
  int k = blockDim.z*blockIdx.z + threadIdx.z;
  if(i>=N-1 || j>=N-1 || k>=N-1 || k<=0 || i<=0 || j<=0) return;
  out[i * N * N + j * N + k] =0.8 *(in[(i - 1) * N * N + j * N + k] + in[(i + 1) * N * N + j * N + k] +
                                    in[i * N * N + (j - 1) * N + k] + in[i * N * N + (j + 1) * N + k] +
                                    in[i * N * N + j * N + (k - 1)] + in[i * N * N + j * N + (k + 1)]);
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
    uint64_t SIZE_BYTES = (N * N * N) * sizeof(double);
    double* h_in = new double[NUM_ELEMS];
    double* h_out_cpu = new double[NUM_ELEMS];
    double* h_out_gpu = new double[NUM_ELEMS];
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
    cudaCheckError(cudaDeviceSynchronize());

    dim3 grid((N+8-1)/8,(N+8-1)/8,(N+8-1)/8);
    dim3 block(8,8,8);
    double* in = nullptr;
    double* out = nullptr;

    cudaEvent_t start, end, start_m, end_m;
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
    naive_kernel<<<grid,block>>>(in, out);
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
    
    assert(check_result(h_out_cpu, h_out_gpu) || printf("ERROR IN NAIVE-KERNEL \n"));
    cout <<" NAIVE-KERNEL time: " << kernel_time*1000.0f << " us\n";
    cout << "Overall time: " << overall_time*1000.0f << "us\n";
    cudaCheckError(cudaFree(in));
    cudaCheckError(cudaFree(out));
    return EXIT_SUCCESS;
}
