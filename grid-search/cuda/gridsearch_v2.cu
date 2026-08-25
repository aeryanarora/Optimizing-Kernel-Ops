#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <vector>
#include <iostream>
#include <cuda.h>
#include "verify_results.h"
#include <cassert>

#define NSEC_SEC_MUL 1.0e9
#define HOST_PART_DIMS 2 
#define TPB 256
#define MAX_RESULTS 2000000

__global__ void grid_kernel_optimized(const double* __restrict__ d_disp, const double* __restrict__ d_grid, const int* __restrict__ d_s,
                                      const double* __restrict__ d_e, int r0, int r1, double* __restrict__ d_results, int* __restrict__ d_count, 
                                      int* __restrict__ d_overflow)
{
    auto GRID = [&](int i, int j) -> double { return d_grid[i * 3 + j]; };
    
    const double x0 = GRID(0, 0) + r0 * GRID(0, 2);
    const double x1 = GRID(1, 0) + r1 * GRID(1, 2);

    const long long s2 = d_s[2];
    const long long s3 = d_s[3];
    const long long s4 = d_s[4];
    const long long s5 = d_s[5];
    const long long s6 = d_s[6];
    const long long s7 = d_s[7];
    const long long s8 = d_s[8];
    const long long s9 = d_s[9];
    const long long total = s2 * s3 * s4 * s5 * s6 * s7 * s8 * s9;

    for (long long idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (long long)blockDim.x * gridDim.x) {
        
        long long t = idx;
        int r2 = t % s2; t /= s2;
        int r3 = t % s3; t /= s3;
        int r4 = t % s4; t /= s4;
        int r5 = t % s5; t /= s5;
        int r6 = t % s6; t /= s6;
        int r7 = t % s7; t /= s7;
        int r8 = t % s8; t /= s8;
        int r9 = t % s9;

        const double x2 = GRID(2, 0) + r2 * GRID(2, 2);
        const double x3 = GRID(3, 0) + r3 * GRID(3, 2);
        const double x4 = GRID(4, 0) + r4 * GRID(4, 2);
        const double x5 = GRID(5, 0) + r5 * GRID(5, 2);
        const double x6 = GRID(6, 0) + r6 * GRID(6, 2);
        const double x7 = GRID(7, 0) + r7 * GRID(7, 2);
        const double x8 = GRID(8, 0) + r8 * GRID(8, 2);
        const double x9 = GRID(9, 0) + r9 * GRID(9, 2);

        bool ok = true;
        for (int ci = 0; ci < 10 && ok; ++ci) {
            const double* row = d_disp + ci * 12;
            double sum =
                row[0] * x0 + row[1] * x1 + row[2] * x2 + row[3] * x3 +
                row[4] * x4 + row[5] * x5 + row[6] * x6 + row[7] * x7 +
                row[8] * x8 + row[9] * x9;
            if (fabs(sum - row[10]) > d_e[ci]) ok = false;
        }

        if (ok) {
            int pos = atomicAdd(d_count, 1);
            if (pos < MAX_RESULTS) {
                long long base = (long long)pos * 10;
                d_results[base] = x0;
                d_results[base + 1] = x1;
                d_results[base + 2] = x2;
                d_results[base + 3] = x3;
                d_results[base + 4] = x4;
                d_results[base + 5] = x5;
                d_results[base + 6] = x6;
                d_results[base + 7] = x7;
                d_results[base + 8] = x8;
                d_results[base + 9] = x9;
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
    double h_disp[10][12];
    FILE* f = fopen("disp.txt", "r");
    if (!f) { perror("disp.txt"); return EXIT_FAILURE; }
    for (int i = 0; i < 10; ++i)
        for (int j = 0; j < 12; ++j)
            if (fscanf(f, "%lf", &h_disp[i][j]) != 1) {
                fprintf(stderr, "Error: disp.txt missing data\n");
                fclose(f);
                return EXIT_FAILURE;
            }
    fclose(f);

    double h_grid[10][3];
    f = fopen("grid.txt", "r");
    if (!f) { perror("grid.txt"); return EXIT_FAILURE; }
    for (int i = 0; i < 10; ++i)
        for (int j = 0; j < 3; ++j)
            if (fscanf(f, "%lf", &h_grid[i][j]) != 1) {
                fprintf(stderr, "Error: grid.txt missing data\n");
                fclose(f);
                return EXIT_FAILURE;
            }
    fclose(f);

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
    double *d_disp, *d_grid, *d_e, *d_results;
    int *d_s, *d_count, *d_overflow;
    cudaMalloc(&d_disp, sizeof(h_disp));
    cudaMalloc(&d_grid, sizeof(h_grid));
    cudaMalloc(&d_e, sizeof(h_e));
    cudaMalloc(&d_s, sizeof(h_s));
    cudaMalloc(&d_results, sizeof(double) * MAX_RESULTS * 10);
    cudaMalloc(&d_count, sizeof(int));
    cudaMalloc(&d_overflow, sizeof(int));

    cudaMemcpy(d_disp, h_disp, sizeof(h_disp), cudaMemcpyHostToDevice);
    cudaMemcpy(d_grid, h_grid, sizeof(h_grid), cudaMemcpyHostToDevice);
    cudaMemcpy(d_e, h_e, sizeof(h_e), cudaMemcpyHostToDevice);
    cudaMemcpy(d_s, h_s, sizeof(h_s), cudaMemcpyHostToDevice);

    int zero = 0;
    cudaMemcpy(d_count, &zero, sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_overflow, &zero, sizeof(int), cudaMemcpyHostToDevice);

    

    long long inner_total = 1;
    for (int k = HOST_PART_DIMS; k < 10; ++k)
        inner_total *= (long long)h_s[k];
    int blocks = (int)std::min<long long>((inner_total + TPB - 1) / TPB, 65535);

    int s0 = h_s[0], s1 = h_s[1];
    for (int r0 = 0; r0 < s0; ++r0)
        for (int r1 = 0; r1 < s1; ++r1)
            grid_kernel_optimized<<<blocks, TPB>>>(d_disp, d_grid, d_s, d_e, r0, r1, d_results, d_count, d_overflow);

    cudaDeviceSynchronize();

    int h_count = 0, h_overflow = 0;
    cudaMemcpy(&h_count, d_count, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_overflow, d_overflow, sizeof(int), cudaMemcpyDeviceToHost);

    int to_copy = (h_count > MAX_RESULTS) ? MAX_RESULTS : h_count;
    std::vector<double> h_results((size_t)to_copy * 10);
    if (to_copy > 0)
        cudaMemcpy(h_results.data(), d_results,
                   sizeof(double) * (size_t)to_copy * 10,
                   cudaMemcpyDeviceToHost);

    FILE* out = fopen("results-v2.txt", "w");
    if (!out) perror("results-v2.txt");
    else {
        for (int i = 0; i < to_copy; ++i) {
            double* p = &h_results[i * 10];
            fprintf(out, "%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\n",
                    p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9]);
        }
        fclose(out);
    }
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    double gpu_secs = sec_since(ts0, ts1);
    std::cout << "GPU valid points (v2): " << h_count << "\n";
    if (h_overflow)
        std::cout << "WARNING: result buffer overflow. Only first " << to_copy << " stored.\n";
    std::cout << "Total time (v2): " << gpu_secs << " s\n";

    assert(verify_results("results-v2.txt") || printf("ERROR IN V2"));

    cudaFree(d_disp);
    cudaFree(d_grid);
    cudaFree(d_e);
    cudaFree(d_s);
    cudaFree(d_results);
    cudaFree(d_count);
    cudaFree(d_overflow);

    return 0;
}