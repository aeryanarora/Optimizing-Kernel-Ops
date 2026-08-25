#include <cassert>
#include <chrono>
#include <cstdlib>
#include <cuda.h>
#include <iostream>
#include <numeric>
#include <iterator>
#include <cstring>

using std::cerr;
using std::cout;
using std::endl;

using std::chrono::duration_cast;
using HR = std::chrono::high_resolution_clock;
using HRTimer = HR::time_point;
using std::chrono::microseconds;
using std::chrono::milliseconds;

#ifndef DIM
#define DIM 20
#endif

// Use DIM as log2(N) so you can scale via -DDIM=
const uint64_t N = 1ull << DIM;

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

__global__ void block_inclusive_scan(const uint32_t* __restrict__ g_in, uint32_t* __restrict__ g_out, 
                                      uint32_t* __restrict__ block_sums, uint64_t n_segment) {
  extern __shared__ uint32_t sh[];
  uint64_t base = blockIdx.x * blockDim.x;
  int tid = threadIdx.x;
  uint64_t idx = base + tid;

  sh[tid] = (idx < n_segment) ? g_in[idx] : 0;
  __syncthreads();

  for (int offset = 1; offset < blockDim.x; offset <<= 1) {
    uint32_t val = (tid >= offset) ? sh[tid - offset] : 0;
    __syncthreads();
    sh[tid] += val;
    __syncthreads();
  }

  if (idx < n_segment) g_out[idx] = sh[tid];

  if (tid == blockDim.x - 1 || idx == n_segment - 1)
    block_sums[blockIdx.x] = sh[tid];
}

__global__ void add_block_offsets(uint32_t* __restrict__ g_data, const uint32_t* __restrict__ block_offsets, uint64_t n_segment) {
  uint64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n_segment) g_data[idx] += block_offsets[blockIdx.x];
}

__host__ void check_result(const uint32_t* ref, const uint32_t* test, uint64_t n) {
  for (uint64_t i = 0; i < n; i++) {
    if (ref[i] != test[i]) {
      cout << "Assertion failed: Mismatch found\n";
      return;
    }
  }
  cout << "Assertion passed\n";
}

__host__ void inclusive_prefix_sum(const uint32_t* in, uint32_t* out, uint64_t n) {
  out[0] = in[0];
  for (uint64_t i = 1; i < n; i++)
    out[i] = out[i - 1] + in[i];
}

__host__ uint64_t choose_chunk_elements() {
  size_t free_b, total_b;
  cudaCheckError(cudaMemGetInfo(&free_b, &total_b));
  double budget = 0.6 * double(free_b);
  uint64_t elems = (uint64_t)(budget / 10.0);
  elems = (elems / 256) * 256;
  return elems > 256 ? elems : 256;
}

__host__ void cte_sum(const uint32_t* h_input, uint32_t* h_output, uint64_t n_total) {
  const int BLOCK = 256;
  size_t sharedMem = BLOCK * sizeof(uint32_t);
  uint64_t chunk = choose_chunk_elements();

  uint32_t *d_in, *d_out, *d_block_sums, *d_block_offsets;
  uint64_t alloc = (n_total < chunk) ? n_total : chunk;
  uint64_t blocks = (alloc + BLOCK - 1) / BLOCK;

  cudaCheckError(cudaMalloc(&d_in, alloc * sizeof(uint32_t)));
  cudaCheckError(cudaMalloc(&d_out, alloc * sizeof(uint32_t)));
  cudaCheckError(cudaMalloc(&d_block_sums, blocks * sizeof(uint32_t)));
  cudaCheckError(cudaMalloc(&d_block_offsets, blocks * sizeof(uint32_t)));

  uint32_t *h_block_sums = new uint32_t[blocks];
  uint32_t *h_block_offsets = new uint32_t[blocks];

  uint64_t processed = 0, global_offset = 0;

  cudaEvent_t start, end;
  cudaCheckError(cudaEventCreate(&start));
  cudaCheckError(cudaEventCreate(&end));
  cudaCheckError(cudaEventRecord(start));

  while (processed < n_total) {
    uint64_t this_n = std::min(chunk, n_total - processed);
    uint64_t grid = (this_n + BLOCK - 1) / BLOCK;

    cudaCheckError(cudaMemcpy(d_in, h_input + processed, this_n * sizeof(uint32_t), cudaMemcpyHostToDevice));

    block_inclusive_scan<<<grid, BLOCK, sharedMem>>>(d_in, d_out, d_block_sums, this_n);
    cudaCheckError(cudaGetLastError());

    cudaCheckError(cudaMemcpy(h_block_sums, d_block_sums, grid * sizeof(uint32_t),cudaMemcpyDeviceToHost));

    uint64_t run = 0;
    for (uint64_t i = 0; i < grid; i++) {
      h_block_offsets[i] = (uint32_t)(run + global_offset);
      run += h_block_sums[i];
    }

    cudaCheckError(cudaMemcpy(d_block_offsets, h_block_offsets, grid * sizeof(uint32_t),cudaMemcpyHostToDevice));

    add_block_offsets<<<grid, BLOCK>>>(d_out, d_block_offsets, this_n);
    cudaCheckError(cudaGetLastError());

    cudaCheckError(cudaMemcpy(h_output + processed, d_out, this_n * sizeof(uint32_t), cudaMemcpyDeviceToHost));

    global_offset += run;
    processed += this_n;
  }

  cudaCheckError(cudaEventRecord(end));
  cudaCheckError(cudaEventSynchronize(end));
  float ms = 0;
  cudaCheckError(cudaEventElapsedTime(&ms, start, end));
  cout << "CTE time: " << ms << " ms\n";

  delete[] h_block_sums;
  delete[] h_block_offsets;
  cudaCheckError(cudaFree(d_in));
  cudaCheckError(cudaFree(d_out));
  cudaCheckError(cudaFree(d_block_sums));
  cudaCheckError(cudaFree(d_block_offsets));
}

__host__ void uvm_sum_baseline(const uint32_t* h_input, uint32_t* h_output, uint64_t n_total) {
  const int BLOCK = 256;
  const size_t shmem = BLOCK * sizeof(uint32_t);

  uint32_t *m_in = nullptr, *m_out = nullptr;
  uint32_t *m_block_sums = nullptr, *m_block_offsets = nullptr;

  cudaCheckError(cudaMallocManaged(&m_in,  n_total * sizeof(uint32_t)));
  cudaCheckError(cudaMallocManaged(&m_out, n_total * sizeof(uint32_t)));

  uint64_t blocks = (n_total + BLOCK - 1) / BLOCK;
  cudaCheckError(cudaMallocManaged(&m_block_sums, blocks * sizeof(uint32_t)));
  cudaCheckError(cudaMallocManaged(&m_block_offsets, blocks * sizeof(uint32_t)));

  std::memcpy(m_in, h_input, n_total * sizeof(uint32_t));

  cudaEvent_t start, end;
  cudaCheckError(cudaEventCreate(&start));
  cudaCheckError(cudaEventCreate(&end));
  cudaCheckError(cudaEventRecord(start));

  block_inclusive_scan<<<(unsigned)blocks, BLOCK, shmem>>>(m_in, m_out, m_block_sums, n_total);
  cudaCheckError(cudaGetLastError());
  cudaCheckError(cudaDeviceSynchronize());

  uint64_t run = 0;
  for (uint64_t i = 0; i < blocks; ++i) {
    m_block_offsets[i] = (uint32_t)run;
    run += m_block_sums[i];
  }

  add_block_offsets<<<(unsigned)blocks, BLOCK>>>(m_out, m_block_offsets, n_total);
  cudaCheckError(cudaGetLastError());
  cudaCheckError(cudaDeviceSynchronize());

  std::memcpy(h_output, m_out, n_total * sizeof(uint32_t));

  cudaCheckError(cudaEventRecord(end));
  cudaCheckError(cudaEventSynchronize(end));
  float ms = 0.f;
  cudaCheckError(cudaEventElapsedTime(&ms, start, end));
  std::cout << "UVM baseline time: " << ms << " ms\n";

  cudaCheckError(cudaFree(m_in));
  cudaCheckError(cudaFree(m_out));
  cudaCheckError(cudaFree(m_block_sums));
  cudaCheckError(cudaFree(m_block_offsets));
}

__host__ void uvm_sum_prefetch(const uint32_t* h_input, uint32_t* h_output, uint64_t n_total) {
  const int BLOCK = 256;
  const size_t shmem = BLOCK * sizeof(uint32_t);

  int dev = 0;
  cudaCheckError(cudaGetDevice(&dev));

  uint32_t *m_in = nullptr, *m_out = nullptr;
  uint32_t *m_block_sums = nullptr, *m_block_offsets = nullptr;

  cudaCheckError(cudaMallocManaged(&m_in, n_total * sizeof(uint32_t)));
  cudaCheckError(cudaMallocManaged(&m_out, n_total * sizeof(uint32_t)));

  uint64_t blocks = (n_total + BLOCK - 1) / BLOCK;
  cudaCheckError(cudaMallocManaged(&m_block_sums, blocks * sizeof(uint32_t)));
  cudaCheckError(cudaMallocManaged(&m_block_offsets, blocks * sizeof(uint32_t)));

  std::memcpy(m_in, h_input, n_total * sizeof(uint32_t));

  cudaEvent_t start, end;
  cudaCheckError(cudaEventCreate(&start));
  cudaCheckError(cudaEventCreate(&end));
  cudaCheckError(cudaEventRecord(start));

  cudaCheckError(cudaMemPrefetchAsync(m_in,  n_total * sizeof(uint32_t), dev));
  cudaCheckError(cudaMemPrefetchAsync(m_out, n_total * sizeof(uint32_t), dev));
  cudaCheckError(cudaMemPrefetchAsync(m_block_sums, blocks * sizeof(uint32_t), dev));
  cudaCheckError(cudaMemPrefetchAsync(m_block_offsets, blocks * sizeof(uint32_t), dev));
  cudaCheckError(cudaDeviceSynchronize());

  block_inclusive_scan<<<(unsigned)blocks, BLOCK, shmem>>>(m_in, m_out, m_block_sums, n_total);
  cudaCheckError(cudaGetLastError());
  cudaCheckError(cudaDeviceSynchronize());

  cudaCheckError(cudaMemPrefetchAsync(m_block_sums, blocks * sizeof(uint32_t),cudaCpuDeviceId));
  cudaCheckError(cudaMemPrefetchAsync(m_block_offsets, blocks * sizeof(uint32_t),cudaCpuDeviceId));
  cudaCheckError(cudaDeviceSynchronize());

  uint64_t run = 0;
  for (uint64_t i = 0; i < blocks; ++i) {
    m_block_offsets[i] = (uint32_t)run;
    run += m_block_sums[i];
  }

  cudaCheckError(cudaMemPrefetchAsync(m_out, n_total * sizeof(uint32_t), dev));
  cudaCheckError(cudaMemPrefetchAsync(m_block_offsets, blocks * sizeof(uint32_t), dev));
  cudaCheckError(cudaDeviceSynchronize());

  add_block_offsets<<<(unsigned)blocks, BLOCK>>>(m_out, m_block_offsets, n_total);
  cudaCheckError(cudaGetLastError());
  cudaCheckError(cudaDeviceSynchronize());

  cudaCheckError(cudaMemPrefetchAsync(m_out,n_total * sizeof(uint32_t), cudaCpuDeviceId));
  cudaCheckError(cudaDeviceSynchronize());

  std::memcpy(h_output, m_out, n_total * sizeof(uint32_t));

  cudaCheckError(cudaEventRecord(end));
  cudaCheckError(cudaEventSynchronize(end));
  float ms = 0.f;
  cudaCheckError(cudaEventElapsedTime(&ms, start, end));
  std::cout << "UVM prefetch time: " << ms << " ms\n";

  cudaCheckError(cudaFree(m_in));
  cudaCheckError(cudaFree(m_out));
  cudaCheckError(cudaFree(m_block_sums));
  cudaCheckError(cudaFree(m_block_offsets));
}

__host__ void uvm_sum_advise_prefetch(const uint32_t* h_input, uint32_t* h_output, uint64_t n_total) {
  const int BLOCK = 256;
  const size_t shmem = BLOCK * sizeof(uint32_t);

  int dev = 0;
  cudaCheckError(cudaGetDevice(&dev));

  uint32_t *m_in = nullptr, *m_out = nullptr;
  uint32_t *m_block_sums = nullptr, *m_block_offsets = nullptr;

  cudaCheckError(cudaMallocManaged(&m_in, n_total * sizeof(uint32_t)));
  cudaCheckError(cudaMallocManaged(&m_out, n_total * sizeof(uint32_t)));

  uint64_t blocks = (n_total + BLOCK - 1) / BLOCK;
  cudaCheckError(cudaMallocManaged(&m_block_sums, blocks * sizeof(uint32_t)));
  cudaCheckError(cudaMallocManaged(&m_block_offsets, blocks * sizeof(uint32_t)));

  std::memcpy(m_in, h_input, n_total * sizeof(uint32_t));

  cudaCheckError(cudaMemAdvise(m_in, n_total * sizeof(uint32_t), cudaMemAdviseSetReadMostly, dev));
  cudaCheckError(cudaMemAdvise(m_in, n_total * sizeof(uint32_t), cudaMemAdviseSetPreferredLocation, dev));
  cudaCheckError(cudaMemAdvise(m_out, n_total * sizeof(uint32_t), cudaMemAdviseSetPreferredLocation, dev));

  cudaCheckError(cudaMemAdvise(m_in, n_total * sizeof(uint32_t), cudaMemAdviseSetAccessedBy, dev));
  cudaCheckError(cudaMemAdvise(m_out, n_total * sizeof(uint32_t), cudaMemAdviseSetAccessedBy, dev));
  cudaCheckError(cudaMemAdvise(m_block_sums, blocks * sizeof(uint32_t),cudaMemAdviseSetAccessedBy, dev));
  cudaCheckError(cudaMemAdvise(m_block_offsets, blocks * sizeof(uint32_t), cudaMemAdviseSetAccessedBy, dev));

  cudaEvent_t start, end;
  cudaCheckError(cudaEventCreate(&start));
  cudaCheckError(cudaEventCreate(&end));
  cudaCheckError(cudaEventRecord(start));

  cudaCheckError(cudaMemPrefetchAsync(m_in, n_total * sizeof(uint32_t), dev));
  cudaCheckError(cudaMemPrefetchAsync(m_out, n_total * sizeof(uint32_t), dev));
  cudaCheckError(cudaMemPrefetchAsync(m_block_sums, blocks * sizeof(uint32_t), dev));
  cudaCheckError(cudaMemPrefetchAsync(m_block_offsets, blocks * sizeof(uint32_t), dev));
  cudaCheckError(cudaDeviceSynchronize());

  block_inclusive_scan<<<(unsigned)blocks, BLOCK, shmem>>>(
      m_in, m_out, m_block_sums, n_total);
  cudaCheckError(cudaGetLastError());
  cudaCheckError(cudaDeviceSynchronize());

  cudaCheckError(cudaMemPrefetchAsync(m_block_sums, blocks * sizeof(uint32_t), cudaCpuDeviceId));
  cudaCheckError(cudaMemPrefetchAsync(m_block_offsets, blocks * sizeof(uint32_t), cudaCpuDeviceId));
  cudaCheckError(cudaDeviceSynchronize());

  uint64_t run = 0;
  for (uint64_t i = 0; i < blocks; ++i) {
    m_block_offsets[i] = (uint32_t)run;
    run += m_block_sums[i];
  }

  cudaCheckError(cudaMemPrefetchAsync(m_out, n_total * sizeof(uint32_t), dev));
  cudaCheckError(cudaMemPrefetchAsync(m_block_offsets, blocks * sizeof(uint32_t), dev));
  cudaCheckError(cudaDeviceSynchronize());

  add_block_offsets<<<(unsigned)blocks, BLOCK>>>(m_out, m_block_offsets, n_total);
  cudaCheckError(cudaGetLastError());
  cudaCheckError(cudaDeviceSynchronize());

  cudaCheckError(cudaMemPrefetchAsync(m_out, n_total * sizeof(uint32_t), cudaCpuDeviceId));
  cudaCheckError(cudaDeviceSynchronize());

  std::memcpy(h_output, m_out, n_total * sizeof(uint32_t));

  cudaCheckError(cudaEventRecord(end));
  cudaCheckError(cudaEventSynchronize(end));
  float ms = 0.f;
  cudaCheckError(cudaEventElapsedTime(&ms, start, end));
  std::cout << "UVM advise+prefetch time: " << ms << " ms\n";

  cudaCheckError(cudaFree(m_in));
  cudaCheckError(cudaFree(m_out));
  cudaCheckError(cudaFree(m_block_sums));
  cudaCheckError(cudaFree(m_block_offsets));
}

__global__ void dummy_kernel() {}

int main() {
  auto* h_input = new uint32_t[N];
  std::fill_n(h_input, N, 1);

  auto* h_cpu_out = new uint32_t[N];
  auto* h_gpu_out = new uint32_t[N];

  inclusive_prefix_sum(h_input, h_cpu_out, N);

  dummy_kernel<<<1, 1>>>();
  cudaCheckError(cudaGetLastError());
  cudaCheckError(cudaDeviceSynchronize());

  cte_sum(h_input, h_gpu_out, N);
  check_result(h_cpu_out, h_gpu_out, N);

  auto* h_output_uvm = new uint32_t[N];

  uvm_sum_baseline(h_input, h_output_uvm, N);
  check_result(h_cpu_out, h_output_uvm, N);

  uvm_sum_prefetch(h_input, h_output_uvm, N);
  check_result(h_cpu_out, h_output_uvm, N);

  uvm_sum_advise_prefetch(h_input, h_output_uvm, N);
  check_result(h_cpu_out, h_output_uvm, N);

  delete[] h_output_uvm;
  delete[] h_input;
  delete[] h_cpu_out;
  delete[] h_gpu_out;

  return 0;
}
