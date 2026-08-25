#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <vector>
#include <iostream>
#include <cstring>
#include <cuda.h>
#include <cassert>
#include "verify_results.h"

#define NSEC_SEC_MUL 1.0e9
#define TPB 256
#define HOST_PART_DIMS 4
#define MAX_RESULTS 2000000

__global__ void grid_kernel_v3(const double* __restrict__ d_disp, const double* __restrict__ d_grid, const int* __restrict__ d_s,         
                               const double* __restrict__ d_e, double kk, int r0, int r1, int r2, int r3, double* __restrict__ d_results, 
                               int* __restrict__ d_count, int* __restrict__ d_overflow)        
{
    auto GRID = [&](int i, int j) -> double { return d_grid[i * 3 + j]; };

    double x[10];
    x[0] = GRID(0, 0) + r0 * GRID(0, 2);
    x[1] = GRID(1, 0) + r1 * GRID(1, 2);
    x[2] = GRID(2, 0) + r2 * GRID(2, 2);
    x[3] = GRID(3, 0) + r3 * GRID(3, 2);

    long long s4 = d_s[4];
    long long s5 = d_s[5];
    long long s6 = d_s[6];
    long long s7 = d_s[7];
    long long s8 = d_s[8];
    long long s9 = d_s[9];
    long long total = s4 * s5 * s6 * s7 * s8 * s9;

    for (long long idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (long long)blockDim.x * gridDim.x) {
        long long t = idx;
        int r4 = t % s4; t /= s4;
        int r5 = t % s5; t /= s5;
        int r6 = t % s6; t /= s6;
        int r7 = t % s7; t /= s7;
        int r8 = t % s8; t /= s8;
        int r9 = t % s9;

        x[4] = GRID(4, 0) + r4 * GRID(4, 2);
        x[5] = GRID(5, 0) + r5 * GRID(5, 2);
        x[6] = GRID(6, 0) + r6 * GRID(6, 2);
        x[7] = GRID(7, 0) + r7 * GRID(7, 2);
        x[8] = GRID(8, 0) + r8 * GRID(8, 2);
        x[9] = GRID(9, 0) + r9 * GRID(9, 2);

        bool ok = true;
        for (int ci = 0; ci < 10 && ok; ++ci) {
            const double* row = d_disp + ci * 12;
            double sum =
                  row[0]*x[0] + row[1]*x[1] + row[2]*x[2] + row[3]*x[3]
                + row[4]*x[4] + row[5]*x[5] + row[6]*x[6] + row[7]*x[7]
                + row[8]*x[8] + row[9]*x[9];
            double q = fabs(sum - row[10]);
            if (q > d_e[ci]) ok = false;
        }

        if (ok) {
            int pos = atomicAdd(d_count, 1);
            if (pos < MAX_RESULTS) {
                double* dst = d_results + (long long)pos * 10;
                for (int k = 0; k < 10; ++k) dst[k] = x[k];
            } else {
                *d_overflow = 1;
            }
        }
    }
}

static inline double sec_since(const timespec& a, const timespec& b) {
    return (b.tv_sec - a.tv_sec) + (b.tv_nsec - a.tv_nsec) / NSEC_SEC_MUL;
}
__global__ void dummy_kernel(){}

int main() {
    // Load inputs on host
    double h_disp[10][12];
    double h_grid[10][3];

    FILE* fd = fopen("disp.txt", "r");
    if (!fd) { perror("disp.txt"); return EXIT_FAILURE; }
    for (int i = 0; i < 10; ++i)
        for (int j = 0; j < 12; ++j)
            if (fscanf(fd, "%lf", &h_disp[i][j]) != 1) {
                fprintf(stderr, "Error: disp.txt missing data\n");
                fclose(fd);
                return EXIT_FAILURE;
            }
    fclose(fd);

    FILE* fg = fopen("grid.txt", "r");
    if (!fg) { perror("grid.txt"); return EXIT_FAILURE; }
    for (int i = 0; i < 10; ++i)
        for (int j = 0; j < 3; ++j)
            if (fscanf(fg, "%lf", &h_grid[i][j]) != 1) {
                fprintf(stderr, "Error: grid.txt missing data\n");
                fclose(fg);
                return EXIT_FAILURE;
            }
    fclose(fg);

    double kk = 0.3;

    double h_e[10];
    for (int i = 0; i < 10; ++i) h_e[i] = kk * h_disp[i][11];
    int h_s[10];
    for (int i = 0; i < 10; ++i) {
        double span = h_grid[i][1] - h_grid[i][0];
        h_s[i] = (int)floor(span / h_grid[i][2]);
        if (h_s[i] < 0) h_s[i] = 0;
    }
    dummy_kernel<<<1,1>>>();
    cudaDeviceSynchronize();
    timespec ts0{}, ts1{};
    clock_gettime(CLOCK_MONOTONIC, &ts0);
    int dev = 0;
    cudaGetDevice(&dev);
    
    double* d_disp = nullptr;
    double* d_grid = nullptr;
    double* d_e = nullptr;
    int* d_s = nullptr;
    double* d_results = nullptr;
    int* d_count = nullptr;
    int* d_overflow = nullptr;

    cudaMallocManaged(&d_disp, sizeof(h_disp));
    cudaMallocManaged(&d_grid, sizeof(h_grid));
    cudaMallocManaged(&d_e, sizeof(h_e));
    cudaMallocManaged(&d_s, sizeof(h_s));
    cudaMallocManaged(&d_results, sizeof(double) * MAX_RESULTS * 10);
    cudaMallocManaged(&d_count, sizeof(int));
    cudaMallocManaged(&d_overflow, sizeof(int));

    std::memcpy(d_disp, h_disp, sizeof(h_disp));
    std::memcpy(d_grid, h_grid, sizeof(h_grid));
    std::memcpy(d_e, h_e, sizeof(h_e));
    std::memcpy(d_s, h_s, sizeof(h_s));
    *d_count = 0;
    *d_overflow = 0;


    cudaMemAdvise(d_disp, sizeof(h_disp), cudaMemAdviseSetPreferredLocation, dev);
    cudaMemAdvise(d_grid, sizeof(h_grid), cudaMemAdviseSetPreferredLocation, dev);
    cudaMemAdvise(d_e, sizeof(h_e), cudaMemAdviseSetPreferredLocation, dev);
    cudaMemAdvise(d_s, sizeof(h_s), cudaMemAdviseSetPreferredLocation, dev);
    cudaMemAdvise(d_results, sizeof(double) * MAX_RESULTS * 10, cudaMemAdviseSetPreferredLocation, dev);
    cudaMemAdvise(d_count, sizeof(int), cudaMemAdviseSetPreferredLocation, dev);
    cudaMemAdvise(d_overflow, sizeof(int), cudaMemAdviseSetPreferredLocation, dev);

    cudaMemAdvise(d_disp, sizeof(h_disp), cudaMemAdviseSetAccessedBy, dev);
    cudaMemAdvise(d_grid, sizeof(h_grid), cudaMemAdviseSetAccessedBy, dev);
    cudaMemAdvise(d_e, sizeof(h_e), cudaMemAdviseSetAccessedBy, dev);
    cudaMemAdvise(d_s, sizeof(h_s), cudaMemAdviseSetAccessedBy, dev);
    cudaMemAdvise(d_results, sizeof(double) * MAX_RESULTS * 10, cudaMemAdviseSetAccessedBy, dev);
    cudaMemAdvise(d_count, sizeof(int), cudaMemAdviseSetAccessedBy, dev);
    cudaMemAdvise(d_overflow, sizeof(int), cudaMemAdviseSetAccessedBy, dev);

    cudaMemPrefetchAsync(d_disp, sizeof(h_disp), dev);
    cudaMemPrefetchAsync(d_grid, sizeof(h_grid), dev);
    cudaMemPrefetchAsync(d_e, sizeof(h_e), dev);
    cudaMemPrefetchAsync(d_s, sizeof(h_s), dev);
    cudaMemPrefetchAsync(d_results, sizeof(double) * MAX_RESULTS * 10, dev);
    cudaMemPrefetchAsync(d_count, sizeof(int), dev);
    cudaMemPrefetchAsync(d_overflow, sizeof(int), dev);
    cudaDeviceSynchronize();


    long long inner_total = 1;
    for (int k = HOST_PART_DIMS; k < 10; ++k)
        inner_total *= (long long)h_s[k];
    int blocks = (int)std::min<long long>((inner_total + TPB - 1) / TPB, 65535);
    if (blocks < 1) blocks = 1;


    

    int s0 = h_s[0], s1 = h_s[1], s2 = h_s[2], s3 = h_s[3];
    for (int r0 = 0; r0 < s0; ++r0)
        for (int r1 = 0; r1 < s1; ++r1)
            for (int r2 = 0; r2 < s2; ++r2)
                for (int r3 = 0; r3 < s3; ++r3)
                    grid_kernel_v3<<<blocks, TPB>>>(d_disp, d_grid, d_s, d_e, kk, r0, r1, r2, r3, d_results, d_count, d_overflow);

    cudaDeviceSynchronize();
    

    cudaMemPrefetchAsync(d_count, sizeof(int), cudaCpuDeviceId);
    cudaMemPrefetchAsync(d_overflow, sizeof(int), cudaCpuDeviceId);
    cudaDeviceSynchronize();

    int total_found = *d_count;
    int overflow = *d_overflow;
    int to_write = (total_found > MAX_RESULTS) ? MAX_RESULTS : total_found;

    if (to_write > 0)
        cudaMemPrefetchAsync(d_results, sizeof(double) * (size_t)to_write * 10, cudaCpuDeviceId);
    cudaDeviceSynchronize();

    FILE* out = fopen("results-v3.txt", "w");
    if (!out) perror("results-v3.txt");
    else {
        for (int i = 0; i < to_write; ++i) {
            double* p = d_results + (size_t)i * 10;
            fprintf(out, "%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\n",
                    p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9]);
        }
        fclose(out);
    }
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    double gpu_secs = sec_since(ts0, ts1);

    std::cout << "GPU valid points (v3 UVM): " << total_found << "\n";
    if (overflow)
        std::cout << "WARNING: result buffer overflow; only first " << to_write << " stored.\n";
    std::cout << "Total time (v3 UVM): " << gpu_secs << " s\n";
    assert(verify_results("results-v3.txt") || printf("ERROR IN V3"));


    cudaFree(d_disp);
    cudaFree(d_grid);
    cudaFree(d_e);
    cudaFree(d_s);
    cudaFree(d_results);
    cudaFree(d_count);
    cudaFree(d_overflow);

    return 0;
}
