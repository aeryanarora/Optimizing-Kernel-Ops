#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <array>
#include <algorithm>

inline bool verify_results(const char* gpu_file) {
    const char* cpu_file = "results-v0.txt";
    double tol = 1e-6;

    FILE* f_cpu = fopen(cpu_file, "r");
    FILE* f_gpu = fopen(gpu_file, "r");
    if (!f_cpu || !f_gpu) {
        perror("verify_results: file open");
        if (f_cpu) fclose(f_cpu);
        if (f_gpu) fclose(f_gpu);
        return false;
    }

    std::vector<std::array<double,10>> cpu_points, gpu_points;
    double vals[10];

    while (fscanf(f_cpu, "%lf%lf%lf%lf%lf%lf%lf%lf%lf%lf",
                  &vals[0], &vals[1], &vals[2], &vals[3], &vals[4],
                  &vals[5], &vals[6], &vals[7], &vals[8], &vals[9]) == 10)
        cpu_points.push_back({vals[0], vals[1], vals[2], vals[3], vals[4],
                              vals[5], vals[6], vals[7], vals[8], vals[9]});

    while (fscanf(f_gpu, "%lf%lf%lf%lf%lf%lf%lf%lf%lf%lf",
                  &vals[0], &vals[1], &vals[2], &vals[3], &vals[4],
                  &vals[5], &vals[6], &vals[7], &vals[8], &vals[9]) == 10)
        gpu_points.push_back({vals[0], vals[1], vals[2], vals[3], vals[4],
                              vals[5], vals[6], vals[7], vals[8], vals[9]});

    fclose(f_cpu);
    fclose(f_gpu);

    auto cmp = [](const std::array<double,10>& a, const std::array<double,10>& b) {
        for (int i = 0; i < 10; ++i)
            if (fabs(a[i] - b[i]) > 1e-12)
                return a[i] < b[i];
        return false;
    };
    std::sort(cpu_points.begin(), cpu_points.end(), cmp);
    std::sort(gpu_points.begin(), gpu_points.end(), cmp);

    size_t n_cpu = cpu_points.size();
    size_t n_gpu = gpu_points.size();

    printf("\n=== VERIFICATION ===\n");
    printf("CPU points: %zu\nGPU points: %zu\n", n_cpu, n_gpu);

    if (n_cpu != n_gpu) {
        printf("Different number of points.\n");
        return false;
    }

    size_t mismatch = 0;
    double max_diff = 0.0;

    for (size_t i = 0; i < n_cpu; ++i) {
        for (int j = 0; j < 10; ++j) {
            double diff = fabs(cpu_points[i][j] - gpu_points[i][j]);
            if (diff > tol) {
                mismatch++;
                if (diff > max_diff) max_diff = diff;
                break;
            }
        }
    }

    printf("Mismatched rows : %zu / %zu\n", mismatch, n_cpu);
    printf("Max difference  : %.8e\n", max_diff);

    if (mismatch == 0)
        printf("Verification PASSED \n");
    else
        printf("Verification FAILED\n");

    return mismatch == 0;
}