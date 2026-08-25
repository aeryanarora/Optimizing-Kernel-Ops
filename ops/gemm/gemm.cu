// gemm sweep: naive vs shmem tiled, cuda
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <sys/time.h>

#include "../../common/cuda_utils.cuh"

#ifndef TILE
#define TILE 32
#endif

__global__ void gemm_naive(const float* __restrict__ A, const float* __restrict__ B,
                           float* __restrict__ C, int n) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= n || col >= n) return;
  float acc = 0.f;
  for (int k = 0; k < n; ++k) acc += A[row * n + k] * B[k * n + col];
  C[row * n + col] = acc;
}

__global__ void gemm_tiled(const float* __restrict__ A, const float* __restrict__ B,
                           float* __restrict__ C, int n) {
  __shared__ float As[TILE][TILE];
  __shared__ float Bs[TILE][TILE];

  int row = blockIdx.y * TILE + threadIdx.y;
  int col = blockIdx.x * TILE + threadIdx.x;
  float acc = 0.f;

  for (int k0 = 0; k0 < n; k0 += TILE) {
    As[threadIdx.y][threadIdx.x] = (row < n && (k0 + threadIdx.x) < n)
                                       ? A[row * n + k0 + threadIdx.x] : 0.f;
    Bs[threadIdx.y][threadIdx.x] = ((k0 + threadIdx.y) < n && col < n)
                                       ? B[(k0 + threadIdx.y) * n + col] : 0.f;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < TILE; ++k) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
    __syncthreads();
  }
  if (row < n && col < n) C[row * n + col] = acc;
}

double rtclock() {
  struct timeval Tp; struct timezone Tzp;
  gettimeofday(&Tp, &Tzp);
  return Tp.tv_sec + Tp.tv_usec * 1.0e-6;
}

void run_size(int n) {
  printf("\n=== gemm N=%d TILE=%d ===\n", n, TILE);
  const size_t bytes = (size_t)n * n * sizeof(float);
  float* A = (float*)malloc(bytes);
  float* B = (float*)malloc(bytes);
  float* C_cpu = (float*)malloc(bytes);
  srand(0);
  for (int i = 0; i < n * n; i++) { A[i] = (float)rand() / RAND_MAX - 0.5f; B[i] = (float)rand() / RAND_MAX - 0.5f; }

  double t0 = rtclock();
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++) {
      float acc = 0.f;
      for (int k = 0; k < n; k++) acc += A[i * n + k] * B[k * n + j];
      C_cpu[i * n + j] = acc;
    }
  double t1 = rtclock();
  printf("cpu ref: %.3f ms\n", (t1 - t0) * 1000.0);

  float *d_A, *d_B, *d_C;
  cudaCheckError(cudaMalloc(&d_A, bytes));
  cudaCheckError(cudaMalloc(&d_B, bytes));
  cudaCheckError(cudaMalloc(&d_C, bytes));
  cudaCheckError(cudaMemcpy(d_A, A, bytes, cudaMemcpyHostToDevice));
  cudaCheckError(cudaMemcpy(d_B, B, bytes, cudaMemcpyHostToDevice));

  dim3 block(TILE, TILE);
  dim3 grid((n + TILE - 1) / TILE, (n + TILE - 1) / TILE);
  const double gflop = 2.0 * n * n * n / 1e9;
  double base_ms = 0.0;

  auto run_variant = [&](const char* stage, const char* name, void(*launch)()) {
    CudaTimer t;
    t.start();
    launch();
    float ms = t.stop_ms();
    cudaCheckError(cudaGetLastError());

    float* h = (float*)malloc(bytes);
    cudaCheckError(cudaMemcpy(h, d_C, bytes, cudaMemcpyDeviceToHost));
    double maxdiff = 0.0; int numdiffs = 0;
    for (int i = 0; i < n * n; i++) {
      double d = fabs((double)C_cpu[i] - (double)h[i]);
      if (d > 1e-2) { numdiffs++; maxdiff = fmax(maxdiff, d); }
    }
    bool ok = numdiffs == 0;
    if (base_ms == 0.0) base_ms = ms;
    double gflops = gflop / (ms / 1e3);
    printf("%-12s kernel: %8.3f ms | %7.2f GFLOP/s | %s\n", name, ms, gflops, ok ? "ok" : "MISMATCH");
    csv_write_row("gemm", n, stage, name, ms, gflops, "GFLOP/s", base_ms / ms, ok);
    free(h);
  };

  static float* s_A; static float* s_B; static float* s_C; static dim3 s_grid, s_block; static int s_n;
  s_A = d_A; s_B = d_B; s_C = d_C; s_grid = grid; s_block = block; s_n = n;
  run_variant("5-cuda", "naive", []{ gemm_naive<<<s_grid, s_block>>>(s_A, s_B, s_C, s_n); });
  run_variant("5-cuda", "shmem tiled", []{ gemm_tiled<<<s_grid, s_block>>>(s_A, s_B, s_C, s_n); });

  cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
  free(A); free(B); free(C_cpu);
}

int main(int argc, char** argv) {
  print_device_info();
  std::vector<int> sizes = {256, 512, 1024, 2048};
  if (argc > 1) {
    sizes.clear();
    for (int i = 1; i < argc; i++) sizes.push_back(atoi(argv[i]));
  }
  cuda_warmup();
  for (int n : sizes) run_size(n);
  return EXIT_SUCCESS;
}
