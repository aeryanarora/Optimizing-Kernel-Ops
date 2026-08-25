// conv3d sweep: basic vs shmem+const, cuda
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <limits>
#include <vector>
#include <sys/time.h>

#include "../../../common/cuda_utils.cuh"

#define THRESHOLD (std::numeric_limits<float>::epsilon())

const int K = 9;
const int R = K / 2;

__constant__ float c_filt3d[K * K * K];

__global__ void kernel3D_basic(const float* in, float* out, const float* filt, uint64_t N) {
  uint64_t x = blockIdx.x * blockDim.x + threadIdx.x;
  uint64_t y = blockIdx.y * blockDim.y + threadIdx.y;
  uint64_t z = blockIdx.z * blockDim.z + threadIdx.z;
  if (x >= N || y >= N || z >= N) return;
  float acc = 0.f;
  for (int k = -R; k <= R; ++k) {
    int zz = int(z) + k;
    for (int j = -R; j <= R; ++j) {
      int yy = int(y) + j;
      for (int i = -R; i <= R; ++i) {
        int xx = int(x) + i;
        float v = 0.f;
        if (0 <= xx && xx < int(N) && 0 <= yy && yy < int(N) && 0 <= zz && zz < int(N))
          v = in[(uint64_t(zz) * N + yy) * N + xx];
        acc += v * filt[(k + R) * K * K + (j + R) * K + (i + R)];
      }
    }
  }
  out[(z * N + y) * N + x] = acc;
}

__global__ void kernel3D_opt(const float* in, float* out, uint64_t N) {
  const int TILE = 8;
  const int SE = TILE + 2 * R;
  const int S2 = SE * SE;
  __shared__ float cube[SE * SE * SE];

  uint64_t ox = blockIdx.x * TILE;
  uint64_t oy = blockIdx.y * TILE;
  uint64_t oz = blockIdx.z * TILE;

  for (int sz = threadIdx.z; sz < SE; sz += blockDim.z) {
    int gz = int(oz) + sz - R;
    for (int sy = threadIdx.y; sy < SE; sy += blockDim.y) {
      int gy = int(oy) + sy - R;
      for (int sx = threadIdx.x; sx < SE; sx += blockDim.x) {
        int gx = int(ox) + sx - R;
        float v = 0.f;
        if (0 <= gx && gx < int(N) && 0 <= gy && gy < int(N) && 0 <= gz && gz < int(N))
          v = in[(uint64_t(gz) * N + uint64_t(gy)) * N + uint64_t(gx)];
        cube[sz * S2 + sy * SE + sx] = v;
      }
    }
  }
  __syncthreads();

  int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
  uint64_t x = ox + tx, y = oy + ty, z = oz + tz;
  if (tx < TILE && ty < TILE && tz < TILE && x < N && y < N && z < N) {
    float acc = 0.f;
#pragma unroll K
    for (int k = 0; k < K; ++k) {
#pragma unroll K
      for (int j = 0; j < K; ++j) {
#pragma unroll K
        for (int i = 0; i < K; ++i)
          acc += cube[(tz + k) * S2 + (ty + j) * SE + (tx + i)] * c_filt3d[(k * K + j) * K + i];
      }
    }
    out[(z * N + y) * N + x] = acc;
  }
}

int check_result_3d(const float* w_ref, const float* w_opt, uint64_t N) {
  int numdiffs = 0;
  for (uint64_t i = 0; i < N * N * N; i++)
    if (std::fabs(w_ref[i] - w_opt[i]) > THRESHOLD) numdiffs++;
  return numdiffs;
}

double rtclock() {
  struct timeval Tp; struct timezone Tzp;
  gettimeofday(&Tp, &Tzp);
  return Tp.tv_sec + Tp.tv_usec * 1.0e-6;
}

void run_size(uint64_t N) {
  printf("\n=== conv3d N=%llu K=%d ===\n", (unsigned long long)N, K);
  const size_t bytes = N * N * N * sizeof(float);
  float* in = (float*)malloc(bytes);
  float* out_cpu = (float*)malloc(bytes);
  float* filt = (float*)malloc(K * K * K * sizeof(float));
  for (uint64_t i = 0; i < N * N * N; i++) in[i] = float(rand()) / float(RAND_MAX);
  for (int i = 0; i < K * K * K; i++) filt[i] = 1.f;

  double s0 = rtclock();
  for (uint64_t z = 0; z < N; ++z)
    for (uint64_t y = 0; y < N; ++y)
      for (uint64_t x = 0; x < N; ++x) {
        float acc = 0.f;
        for (int k = -R; k <= R; ++k) {
          int zz = int(z) + k;
          for (int j = -R; j <= R; ++j) {
            int yy = int(y) + j;
            for (int i = -R; i <= R; ++i) {
              int xx = int(x) + i;
              if (0 <= xx && xx < int(N) && 0 <= yy && yy < int(N) && 0 <= zz && zz < int(N))
                acc += in[(uint64_t(zz) * N + yy) * N + xx];
            }
          }
        }
        out_cpu[(z * N + y) * N + x] = acc;
      }
  double s1 = rtclock();
  printf("cpu ref: %.3f ms\n", (s1 - s0) * 1000.0);

  float *d_in, *d_out, *d_f;
  cudaCheckError(cudaMalloc(&d_in, bytes));
  cudaCheckError(cudaMalloc(&d_out, bytes));
  cudaCheckError(cudaMalloc(&d_f, K * K * K * sizeof(float)));
  cudaCheckError(cudaMemcpy(d_in, in, bytes, cudaMemcpyHostToDevice));
  cudaCheckError(cudaMemcpy(d_f, filt, K * K * K * sizeof(float), cudaMemcpyHostToDevice));
  cudaCheckError(cudaMemcpyToSymbol(c_filt3d, filt, K * K * K * sizeof(float)));

  dim3 b(8, 8, 8);
  dim3 g((N + 7) / 8, (N + 7) / 8, (N + 7) / 8);
  double base_ms = 0.0;
  const double gflop = 2.0 * N * N * N * K * K * K / 1e9;

  {
    CudaTimer t;
    t.start();
    kernel3D_basic<<<g, b>>>(d_in, d_out, d_f, N);
    float ms = t.stop_ms();
    cudaCheckError(cudaGetLastError());
    float* h = (float*)malloc(bytes);
    cudaCheckError(cudaMemcpy(h, d_out, bytes, cudaMemcpyDeviceToHost));
    bool ok = check_result_3d(out_cpu, h, N) == 0;
    base_ms = ms;
    double gflops = gflop / (ms / 1e3);
    printf("basic        kernel: %8.3f ms | %7.2f GFLOP/s | %s\n", ms, gflops, ok ? "ok" : "MISMATCH");
    csv_write_row("conv3d", (long long)N, "5-cuda", "basic", ms, gflops, "GFLOP/s", 1.0, ok);
    free(h);
  }
  {
    CudaTimer t;
    t.start();
    kernel3D_opt<<<g, b>>>(d_in, d_out, N);
    float ms = t.stop_ms();
    cudaCheckError(cudaGetLastError());
    float* h = (float*)malloc(bytes);
    cudaCheckError(cudaMemcpy(h, d_out, bytes, cudaMemcpyDeviceToHost));
    bool ok = check_result_3d(out_cpu, h, N) == 0;
    double gflops = gflop / (ms / 1e3);
    printf("shmem+const  kernel: %8.3f ms | %7.2f GFLOP/s | %s\n", ms, gflops, ok ? "ok" : "MISMATCH");
    csv_write_row("conv3d", (long long)N, "5-cuda", "shmem+const", ms, gflops, "GFLOP/s", base_ms / ms, ok);
    free(h);
  }

  cudaFree(d_in); cudaFree(d_out); cudaFree(d_f);
  free(in); free(out_cpu); free(filt);
}

int main(int argc, char** argv) {
  print_device_info();
  std::vector<uint64_t> sizes = {32, 48, 64};
  if (argc > 1) {
    sizes.clear();
    for (int i = 1; i < argc; i++) sizes.push_back(strtoull(argv[i], nullptr, 10));
  }
  cuda_warmup();
  for (uint64_t N : sizes) run_size(N);
  return EXIT_SUCCESS;
}
