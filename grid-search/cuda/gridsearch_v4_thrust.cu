#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>
#include <algorithm>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/copy.h>
#include <thrust/iterator/counting_iterator.h>
#include <cuda.h>
#include "verify_results.h"
using namespace std;

#define NUM_DIM 10
#define CHUNK_SIZE (1LL << 27)

struct ValidPoint {
    const double* coeffs;
    const double* grid;
    const double* eps;
    const long long* limits;

    __host__ __device__
    bool operator()(long long index) const {
        long long rem[NUM_DIM];
        double vars[NUM_DIM];
        for (int i = NUM_DIM - 1; i >= 0; --i) {
            long long s = limits[i];
            rem[i] = (s > 0) ? (index % s) : 0;
            index = (s > 0) ? (index / s) : 0;
            vars[i] = grid[i * 3] + rem[i] * grid[i * 3 + 2];
        }
        for (int r = 0; r < NUM_DIM; ++r) {
            const double* row = &coeffs[r * 12];
            double sum =
                row[0]*vars[0] + row[1]*vars[1] + row[2]*vars[2] + row[3]*vars[3] +
                row[4]*vars[4] + row[5]*vars[5] + row[6]*vars[6] + row[7]*vars[7] +
                row[8]*vars[8] + row[9]*vars[9];
            if (fabs(sum - row[10]) > eps[r]) return false;
        }
        return true;
    }
};
__global__ void dummy_kernel(){}

int main() {
    double coeff[NUM_DIM][12];
    FILE* f = fopen("disp.txt", "r");
    if (!f) { perror("disp.txt"); return EXIT_FAILURE; }
    for (int i = 0; i < NUM_DIM; ++i)
        for (int j = 0; j < 12; ++j)
            if (fscanf(f, "%lf", &coeff[i][j]) != 1) { fclose(f); return EXIT_FAILURE; }
    fclose(f);

    double grid_data[NUM_DIM][3];
    f = fopen("grid.txt", "r");
    if (!f) { perror("grid.txt"); return EXIT_FAILURE; }
    for (int i = 0; i < NUM_DIM; ++i)
        for (int j = 0; j < 3; ++j)
            if (fscanf(f, "%lf", &grid_data[i][j]) != 1) { fclose(f); return EXIT_FAILURE; }
    fclose(f);

    const double k = 0.3;
    double tol[NUM_DIM];
    long long grid_steps[NUM_DIM];
    for (int i = 0; i < NUM_DIM; ++i) {
        tol[i] = k * coeff[i][11];
        double span = grid_data[i][1] - grid_data[i][0];
        grid_steps[i] = (long long)floor(span / grid_data[i][2]);
        if (grid_steps[i] < 0) grid_steps[i] = 0;
    }

    long long total_iter = 1;
    for (int i = 0; i < NUM_DIM; ++i) {
        if (grid_steps[i] == 0) { total_iter = 0; break; }
        total_iter *= grid_steps[i];
    }
    dummy_kernel<<<1,1>>>();
    cudaDeviceSynchronize();
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    thrust::device_vector<double> dev_coeff(NUM_DIM * 12);
    thrust::device_vector<double> dev_grid(NUM_DIM * 3);
    thrust::device_vector<double> dev_tol(NUM_DIM);
    thrust::device_vector<long long> dev_steps(NUM_DIM);

    cudaMemcpy(thrust::raw_pointer_cast(dev_coeff.data()), coeff, sizeof(coeff), cudaMemcpyHostToDevice);
    cudaMemcpy(thrust::raw_pointer_cast(dev_grid.data()), grid_data, sizeof(grid_data), cudaMemcpyHostToDevice);
    cudaMemcpy(thrust::raw_pointer_cast(dev_tol.data()), tol, sizeof(tol), cudaMemcpyHostToDevice);
    cudaMemcpy(thrust::raw_pointer_cast(dev_steps.data()), grid_steps, sizeof(grid_steps), cudaMemcpyHostToDevice);

    ValidPoint predicate{
        thrust::raw_pointer_cast(dev_coeff.data()),
        thrust::raw_pointer_cast(dev_grid.data()),
        thrust::raw_pointer_cast(dev_tol.data()),
        thrust::raw_pointer_cast(dev_steps.data())
    };

    

    ofstream fout("results-v4.txt");
    fout << fixed << setprecision(6);
    long long total_valid = 0;

    for (long long begin = 0; begin < total_iter; begin += CHUNK_SIZE) {
        long long end = min(begin + CHUNK_SIZE, total_iter);
        thrust::counting_iterator<long long> it_begin(begin), it_end(end);
        thrust::device_vector<long long> dev_valid(end - begin);
        auto valid_end = thrust::copy_if(it_begin, it_end, dev_valid.begin(), predicate);
        long long count = valid_end - dev_valid.begin();
        total_valid += count;

        if (count > 0) {
            thrust::host_vector<long long> host_valid(count);
            thrust::copy(dev_valid.begin(), valid_end, host_valid.begin());
            for (long long idx : host_valid) {
                double vars[NUM_DIM];
                long long tmp = idx;
                for (int i = NUM_DIM - 1; i >= 0; --i) {
                    long long s = grid_steps[i];
                    long long r = (s > 0) ? (tmp % s) : 0;
                    tmp = (s > 0) ? (tmp / s) : 0;
                    vars[i] = grid_data[i][0] + r * grid_data[i][2];
                }
                for (int j = 0; j < NUM_DIM; ++j) {
                    fout << vars[j];
                    if (j + 1 < NUM_DIM) fout << '\t';
                }
                fout << '\n';
            }
        }
    }

    fout.close();
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    cout << "Total time (v4-Thrust): " << (ms * 1e-3) << " s\n";
    cout << "GPU valid points (v4): " << total_valid << "\n";
    verify_results("results-v4.txt");
    return 0;
}
