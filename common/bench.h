#pragma once
// Shared benchmark harness for all CPU ops in this repo.
//
// Every op is benchmarked across the same five stages so the numbers are
// comparable op-to-op:
//
//   stage 1  baseline   textbook implementation, no tricks
//   stage 2  cpu-opt    loop reorder / LICM / unroll / cache blocking
//   stage 3  simd       explicit SSE4 or AVX2+FMA intrinsics
//   stage 4  openmp     stage 3 parallelised across cores
//   stage 5  cuda       separate .cu file, run via ops/Makefile.cuda
//
// Timing policy: one warmup run, then BENCH_REPS timed runs, report the MEDIAN.
// Median rather than mean because on a shared machine one descheduled run
// poisons the mean and nothing in the summary tells you it did.
//
// Correctness policy: every variant is checked against the stage-1 baseline on
// the same input. Integer kernels use exact comparison; float kernels use a
// RELATIVE tolerance scaled by reduction length, because reassociating a float
// sum legitimately changes the low bits, and an exact check would falsely flag
// the fast variants as broken.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace bench {

using Clock = std::chrono::high_resolution_clock;

inline int env_int(const char* name, int fallback) {
  const char* v = std::getenv(name);
  return v ? std::atoi(v) : fallback;
}

inline double time_median_ms(const std::function<void()>& fn, int reps) {
  fn();  // warmup: page faults, cache fill, branch predictor training
  std::vector<double> s;
  s.reserve(reps);
  for (int r = 0; r < reps; ++r) {
    const auto t0 = Clock::now();
    fn();
    const auto t1 = Clock::now();
    s.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  std::sort(s.begin(), s.end());
  return s[s.size() / 2];
}

// ------------------------------------------------------------------ memory
inline void* alloc_aligned(size_t bytes, size_t align = 64) {
  void* p = nullptr;
  size_t rounded = ((bytes + align - 1) / align) * align;
  if (posix_memalign(&p, align, rounded) != 0) {
    std::fprintf(stderr, "allocation of %zu bytes failed\n", rounded);
    std::exit(1);
  }
  return p;
}

template <typename T>
T* alloc_n(size_t n, size_t align = 64) {
  return static_cast<T*>(alloc_aligned(n * sizeof(T), align));
}

// Deterministic LCG so every run on every machine sees identical input.
template <typename T>
inline void fill_random(T* p, size_t n, unsigned seed = 42) {
  uint32_t s = seed ? seed : 1;
  for (size_t i = 0; i < n; ++i) {
    s = s * 1664525u + 1013904223u;
    p[i] = static_cast<T>(static_cast<double>(s >> 8) /
                              static_cast<double>(1u << 24) - 0.5);
  }
}

inline void fill_random_u64(uint64_t* p, size_t n, unsigned seed = 42) {
  uint32_t s = seed ? seed : 1;
  for (size_t i = 0; i < n; ++i) {
    s = s * 1664525u + 1013904223u;
    p[i] = static_cast<uint64_t>(s % 1000);
  }
}

inline void fill_random_i32(int* p, size_t n, unsigned seed = 42) {
  uint32_t s = seed ? seed : 1;
  for (size_t i = 0; i < n; ++i) {
    s = s * 1664525u + 1013904223u;
    p[i] = static_cast<int>(s % 16);
  }
}

// ------------------------------------------------------------- comparison
template <typename T>
inline bool exact_equal(const T* ref, const T* got, size_t n) {
  return std::memcmp(ref, got, n * sizeof(T)) == 0;
}

// rel_tol should scale with the reduction length of the kernel.
template <typename T>
inline bool almost_equal(const T* ref, const T* got, size_t n, double rel_tol) {
  for (size_t i = 0; i < n; ++i) {
    const double a = static_cast<double>(ref[i]);
    const double b = static_cast<double>(got[i]);
    if (!std::isfinite(b)) return false;
    if (std::fabs(a - b) / std::max(1.0, std::fabs(a)) > rel_tol) return false;
  }
  return true;
}

// ------------------------------------------------------------------ table
enum Stage { BASELINE = 1, CPU_OPT = 2, SIMD = 3, OPENMP = 4 };

inline const char* stage_name(int s) {
  switch (s) {
    case BASELINE: return "1-baseline";
    case CPU_OPT:  return "2-cpu-opt";
    case SIMD:     return "3-simd";
    case OPENMP:   return "4-openmp";
    default:       return "?";
  }
}

// A registered variant: stage, display name, the thing to run, and a predicate
// that says whether its output matched the baseline.
struct Variant {
  int stage;
  std::string name;
  std::function<void()> run;
  std::function<bool()> check;
};

class Runner {
 public:
  Runner(const char* op, const char* metric_label, const char* size_label)
      : op_(op), metric_(metric_label), size_label_(size_label) {
    reps_ = env_int("BENCH_REPS", 5);
    const char* csv = std::getenv("BENCH_CSV");
    if (csv) {
      csv_ = std::fopen(csv, "a");
      if (csv_ && std::ftell(csv_) == 0)
        std::fprintf(csv_,
                     "op,size,stage,variant,median_ms,metric,metric_unit,"
                     "speedup,correct,threads\n");
    }
  }
  ~Runner() { if (csv_) std::fclose(csv_); }

  void set_threads(int t) { threads_ = t; }

  // work_metric maps elapsed ms -> the throughput number for this op.
  void run(long long size, const std::vector<Variant>& variants,
           const std::function<double(double)>& work_metric) {
    std::printf("\n=== %s | %s = %lld ===\n", op_.c_str(), size_label_.c_str(),
                size);
    std::printf("%-11s %-26s %12s %11s %9s %8s\n", "stage", "variant",
                "median(ms)", metric_.c_str(), "speedup", "correct");
    std::printf("%s\n", std::string(82, '-').c_str());

    double base_ms = 0.0;
    for (const auto& v : variants) {
      const double ms = time_median_ms(v.run, reps_);
      const bool ok = v.check ? v.check() : true;
      if (v.stage == BASELINE && base_ms == 0.0) base_ms = ms;
      const double metric = work_metric(ms);
      std::printf("%-11s %-26s %12.3f %11.2f %8.2fx %8s\n", stage_name(v.stage),
                  v.name.c_str(), ms, metric, base_ms / ms, ok ? "yes" : "NO");
      if (csv_) {
        std::fprintf(csv_, "%s,%lld,%s,%s,%.4f,%.4f,%s,%.4f,%s,%d\n",
                     op_.c_str(), size, stage_name(v.stage), v.name.c_str(), ms,
                     metric, metric_.c_str(), base_ms / ms, ok ? "yes" : "no",
                     threads_);
        std::fflush(csv_);
      }
    }
  }

 private:
  std::string op_, metric_, size_label_;
  int reps_ = 5;
  int threads_ = 1;
  std::FILE* csv_ = nullptr;
};

// Parse a size sweep from argv, else use the op's own default list.
//   ./bench_gemm 256 512 1024
inline std::vector<long long> sizes_from_args(int argc, char** argv,
                                              std::vector<long long> defaults) {
  if (argc <= 1) return defaults;
  std::vector<long long> out;
  for (int i = 1; i < argc; ++i) out.push_back(std::atoll(argv[i]));
  return out;
}

}  // namespace bench
