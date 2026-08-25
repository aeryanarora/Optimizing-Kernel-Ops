#pragma once
// Shared CUDA helpers: error checking, event-based kernel timing, and the
// distinction between "kernel time" and "end-to-end time" that shows up in
// every benchmark table in this repo.
//
// Why both timings matter: for the memory-bound kernels here (stencil,
// convolution, transpose) the H2D/D2H transfer usually dominates end-to-end
// time, so a kernel-only speedup of 20x can be a wall-clock speedup of 1.2x.
// Reporting only kernel time is the most common way GPU benchmarks lie.

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define cudaCheckError(ans) \
  { gpuAssert((ans), __FILE__, __LINE__); }

inline void gpuAssert(cudaError_t code, const char* file, int line,
                      bool abort = true) {
  if (code != cudaSuccess) {
    std::fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file,
                 line);
    if (abort) std::exit(code);
  }
}

// RAII wrapper around a cudaEvent pair.
struct CudaTimer {
  cudaEvent_t start_ev, stop_ev;
  CudaTimer() {
    cudaCheckError(cudaEventCreate(&start_ev));
    cudaCheckError(cudaEventCreate(&stop_ev));
  }
  ~CudaTimer() {
    cudaEventDestroy(start_ev);
    cudaEventDestroy(stop_ev);
  }
  void start() { cudaCheckError(cudaEventRecord(start_ev)); }
  float stop_ms() {
    cudaCheckError(cudaEventRecord(stop_ev));
    cudaCheckError(cudaEventSynchronize(stop_ev));
    float ms = 0.f;
    cudaCheckError(cudaEventElapsedTime(&ms, start_ev, stop_ev));
    return ms;
  }
};

// The first kernel launch in a process pays context-creation cost (100ms+).
// Every benchmark must call this before timing anything.
__global__ inline void warmup_kernel() {}

inline void cuda_warmup() {
  warmup_kernel<<<1, 1>>>();
  cudaCheckError(cudaDeviceSynchronize());
}

inline void print_device_info() {
  int dev = 0;
  cudaDeviceProp prop{};
  cudaCheckError(cudaGetDevice(&dev));
  cudaCheckError(cudaGetDeviceProperties(&prop, dev));
  std::printf("Device: %s | SMs: %d | peak mem BW: %.1f GB/s | shared/block: %zu KB\n",
              prop.name, prop.multiProcessorCount,
              2.0 * prop.memoryClockRate * (prop.memoryBusWidth / 8) / 1.0e6,
              prop.sharedMemPerBlock / 1024);
}

// csv row writer, mirrors common/bench.h's schema so cpu/gpu logs line up.
// header: op,size,stage,variant,median_ms,metric,metric_unit,speedup,correct,threads,note
inline void csv_write_row(const char* op, long long size, const char* stage,
                          const char* variant, double ms, double metric,
                          const char* metric_unit, double speedup, bool correct,
                          const char* note = "") {
  const char* csv = std::getenv("BENCH_CSV");
  if (!csv) return;
  std::FILE* f = std::fopen(csv, "a");
  if (!f) return;
  std::fseek(f, 0, SEEK_END);
  if (std::ftell(f) == 0)
    std::fprintf(f, "op,size,stage,variant,median_ms,metric,metric_unit,speedup,correct,threads,note\n");
  std::fprintf(f, "%s,%lld,%s,%s,%.4f,%.4f,%s,%.4f,%s,1,%s\n", op, size, stage,
               variant, ms, metric, metric_unit, speedup, correct ? "yes" : "no", note);
  std::fclose(f);
}
