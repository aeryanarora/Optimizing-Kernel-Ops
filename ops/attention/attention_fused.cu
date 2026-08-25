// fused attention sweep: online-softmax kernel, cuda
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>
#include <algorithm>

#include "../../common/cuda_utils.cuh"

using std::cout;

#ifndef D_MODEL
#define D_MODEL 64
#endif
#ifndef BQ
#define BQ 32   // query rows per block
#endif
#ifndef BK
#define BK 32   // key rows per streaming tile
#endif

const int D = D_MODEL;

// online-softmax: m/l running max/sum, rescaled by alpha as new tiles stream in
__global__ void fused_attention_kernel(const float* __restrict__ Q,
                                       const float* __restrict__ K,
                                       const float* __restrict__ V,
                                       float* __restrict__ O, float scale, int S) {
  __shared__ float k_tile[BK][D_MODEL];
  __shared__ float v_tile[BK][D_MODEL];

  const int qi = blockIdx.x * BQ + threadIdx.x;
  float q_row[D_MODEL];
  if (qi < S)
#pragma unroll
    for (int d = 0; d < D; ++d) q_row[d] = Q[qi * D + d];

  float m_i = -INFINITY;
  float l_i = 0.0f;
  float acc[D_MODEL];
#pragma unroll
  for (int d = 0; d < D; ++d) acc[d] = 0.0f;

  for (int k0 = 0; k0 < S; k0 += BK) {
    const int tile_len = min(BK, S - k0);
    for (int r = threadIdx.x; r < tile_len; r += blockDim.x) {
#pragma unroll
      for (int d = 0; d < D; ++d) {
        k_tile[r][d] = K[(k0 + r) * D + d];
        v_tile[r][d] = V[(k0 + r) * D + d];
      }
    }
    __syncthreads();

    if (qi < S) {
      float scores[BK];
      float tile_max = -INFINITY;
      for (int r = 0; r < tile_len; ++r) {
        float s = 0.0f;
#pragma unroll
        for (int d = 0; d < D; ++d) s += q_row[d] * k_tile[r][d];
        s *= scale;
        scores[r] = s;
        tile_max = fmaxf(tile_max, s);
      }

      const float m_new = fmaxf(m_i, tile_max);
      const float alpha = __expf(m_i - m_new);
      float tile_sum = 0.0f;
      for (int r = 0; r < tile_len; ++r) {
        scores[r] = __expf(scores[r] - m_new);
        tile_sum += scores[r];
      }

      l_i = l_i * alpha + tile_sum;
#pragma unroll
      for (int d = 0; d < D; ++d) {
        float pv = 0.0f;
        for (int r = 0; r < tile_len; ++r) pv += scores[r] * v_tile[r][d];
        acc[d] = acc[d] * alpha + pv;
      }
      m_i = m_new;
    }
    __syncthreads();
  }

  if (qi < S) {
    const float inv_l = 1.0f / l_i;
#pragma unroll
    for (int d = 0; d < D; ++d) O[qi * D + d] = acc[d] * inv_l;
  }
}

void attention_cpu_ref(const float* Q, const float* K, const float* V, float* O, int S) {
  const float scale = 1.0f / std::sqrt((float)D);
  std::vector<float> scores((size_t)S * S);
  for (int i = 0; i < S; i++)
    for (int j = 0; j < S; j++) {
      float acc = 0.f;
      for (int d = 0; d < D; d++) acc += Q[i * D + d] * K[j * D + d];
      scores[i * S + j] = acc * scale;
    }
  for (int i = 0; i < S; i++) {
    float* row = &scores[(size_t)i * S];
    float mx = row[0];
    for (int j = 1; j < S; j++) mx = std::max(mx, row[j]);
    float sum = 0.f;
    for (int j = 0; j < S; j++) { row[j] = std::exp(row[j] - mx); sum += row[j]; }
    for (int j = 0; j < S; j++) row[j] /= sum;
  }
  for (int i = 0; i < S; i++)
    for (int d = 0; d < D; d++) {
      float acc = 0.f;
      for (int j = 0; j < S; j++) acc += scores[i * S + j] * V[j * D + d];
      O[i * D + d] = acc;
    }
}

void run_size(int S) {
  printf("\n=== attention seq_len=%d d_model=%d BQ=%d BK=%d ===\n", S, D, BQ, BK);
  const size_t qkv_bytes = (size_t)S * D * sizeof(float);
  float* Q = (float*)malloc(qkv_bytes);
  float* K = (float*)malloc(qkv_bytes);
  float* V = (float*)malloc(qkv_bytes);
  float* O_ref = (float*)malloc(qkv_bytes);
  float* O_gpu = (float*)malloc(qkv_bytes);

  srand(0);
  for (size_t i = 0; i < (size_t)S * D; i++) {
    Q[i] = (float)rand() / RAND_MAX - 0.5f;
    K[i] = (float)rand() / RAND_MAX - 0.5f;
    V[i] = (float)rand() / RAND_MAX - 0.5f;
  }

  attention_cpu_ref(Q, K, V, O_ref, S);

  float *d_Q, *d_K, *d_V, *d_O;
  cudaCheckError(cudaMalloc(&d_Q, qkv_bytes));
  cudaCheckError(cudaMalloc(&d_K, qkv_bytes));
  cudaCheckError(cudaMalloc(&d_V, qkv_bytes));
  cudaCheckError(cudaMalloc(&d_O, qkv_bytes));
  cudaCheckError(cudaMemcpy(d_Q, Q, qkv_bytes, cudaMemcpyHostToDevice));
  cudaCheckError(cudaMemcpy(d_K, K, qkv_bytes, cudaMemcpyHostToDevice));
  cudaCheckError(cudaMemcpy(d_V, V, qkv_bytes, cudaMemcpyHostToDevice));

  const float scale = 1.0f / std::sqrt((float)D);
  const int n_blocks = (S + BQ - 1) / BQ;

  CudaTimer t;
  t.start();
  fused_attention_kernel<<<n_blocks, BQ>>>(d_Q, d_K, d_V, d_O, scale, S);
  float ms = t.stop_ms();
  cudaCheckError(cudaGetLastError());

  cudaCheckError(cudaMemcpy(O_gpu, d_O, qkv_bytes, cudaMemcpyDeviceToHost));

  int numdiffs = 0;
  const double THRESHOLD = 1e-3;
  for (size_t i = 0; i < (size_t)S * D; i++)
    if (std::fabs((double)O_ref[i] - (double)O_gpu[i]) > THRESHOLD) numdiffs++;
  bool ok = numdiffs == 0;

  const double gflop = 4.0 * (double)S * S * D / 1e9;
  double gflops = gflop / (ms / 1e3);
  printf("fused        kernel: %8.3f ms | %7.2f GFLOP/s | %s\n", ms, gflops, ok ? "ok" : "MISMATCH");
  csv_write_row("attention", S, "5-cuda", "fused online-softmax", ms, gflops, "GFLOP/s", 1.0, ok);

  cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
  free(Q); free(K); free(V); free(O_ref); free(O_gpu);
}

int main(int argc, char** argv) {
  print_device_info();
  std::vector<int> sizes = {128, 256, 512, 1024, 2048};
  if (argc > 1) {
    sizes.clear();
    for (int i = 1; i < argc; i++) sizes.push_back(atoi(argv[i]));
  }
  cuda_warmup();
  for (int S : sizes) run_size(S);
  return EXIT_SUCCESS;
}
