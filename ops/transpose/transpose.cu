// transpose sweep: naive vs shmem tiled (padded), cuda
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

__global__ void transpose_naive(const float* __restrict__ A, float* __restrict__ B, int n) {
  int x = blockIdx.x * TILE + threadIdx.x;
  int y = blockIdx.y * TILE + threadIdx.y;
  if (x < n && y < n) B[x * n + y] = A[y * n + x];
}

__global__ void transpose_tiled(const float* __restrict__ A, float* __restrict__ B, int n) {
  __shared__ float tile[TILE][TILE + 1];  // +1 pad avoids bank conflicts

  int x = blockIdx.x * TILE + threadIdx.x;
  int y = blockIdx.y * TILE + threadIdx.y;
  if (x < n && y < n) tile[threadIdx.y][threadIdx.x] = A[y * n + x];
  __syncthreads();

  int out_x = blockIdx.y * TILE + threadIdx.x;
  int out_y = blockIdx.x * TILE + threadIdx.y;
  if (out_x < n && out_y < n) B[out_y * n + out_x] = tile[threadIdx.x][threadIdx.y];
}

void run_size(int n) {
  printf("\n=== transpose N=%d TILE=%d ===\n", n, TILE);
  const size_t bytes = (size_t)n * n * sizeof(float);
  float* A = (float*)malloc(bytes);
  float* B_ref = (float*)malloc(bytes);
  srand(0);
  for (int i = 0; i < n * n; i++) A[i] = (float)rand() / RAND_MAX - 0.5f;
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++) B_ref[j * n + i] = A[i * n + j];

  float *d_A, *d_B;
  cudaCheckError(cudaMalloc(&d_A, bytes));
  cudaCheckError(cudaMalloc(&d_B, bytes));
  cudaCheckError(cudaMemcpy(d_A, A, bytes, cudaMemcpyHostToDevice));

  dim3 block(TILE, TILE);
  dim3 grid((n + TILE - 1) / TILE, (n + TILE - 1) / TILE);
  const double gb = 2.0 * n * n * sizeof(float) / 1e9;
  double base_ms = 0.0;

  static float* s_A; static float* s_B; static dim3 s_grid, s_block; static int s_n;
  s_A = d_A; s_B = d_B; s_grid = grid; s_block = block; s_n = n;

  auto run_variant = [&](const char* stage, const char* name, void(*launch)()) {
    CudaTimer t;
    t.start();
    launch();
    float ms = t.stop_ms();
    cudaCheckError(cudaGetLastError());

    float* h = (float*)malloc(bytes);
    cudaCheckError(cudaMemcpy(h, d_B, bytes, cudaMemcpyDeviceToHost));
    bool ok = memcmp(h, B_ref, bytes) == 0;
    if (base_ms == 0.0) base_ms = ms;
    double gbps = gb / (ms / 1e3);
    printf("%-12s kernel: %8.3f ms | %7.2f GB/s | %s\n", name, ms, gbps, ok ? "ok" : "MISMATCH");
    csv_write_row("transpose", n, stage, name, ms, gbps, "GB/s", base_ms / ms, ok);
    free(h);
  };

  run_variant("5-cuda", "naive", []{ transpose_naive<<<s_grid, s_block>>>(s_A, s_B, s_n); });
  run_variant("5-cuda", "shmem tiled", []{ transpose_tiled<<<s_grid, s_block>>>(s_A, s_B, s_n); });

  cudaFree(d_A); cudaFree(d_B);
  free(A); free(B_ref);
}

int main(int argc, char** argv) {
  print_device_info();
  std::vector<int> sizes = {1024, 2048, 4096, 8192};
  if (argc > 1) {
    sizes.clear();
    for (int i = 1; i < argc; i++) sizes.push_back(atoi(argv[i]));
  }
  cuda_warmup();
  for (int n : sizes) run_size(n);
  return EXIT_SUCCESS;
}
