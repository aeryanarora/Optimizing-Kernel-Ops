#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>
#include <fstream>
#include <iostream>
#include <omp.h>

#define NSEC_SEC_MUL (1.0e9)

struct Parameter { double start; double end; double step; };
struct Constraint { double c[10]; double d; double ey; };

void gridloopsearch(const Parameter grid[10], const Constraint cons[10], double kk);

struct timespec begin_grid, end_main;
double a[120];
double b[30];

int main() {
    int i = 0, j = 0;
    FILE* fp = fopen("./disp.txt", "r");
    if (fp == NULL) { printf("Error: could not open disp.txt\n"); return 1; }
    while (i < 120 && fscanf(fp, "%lf", &a[i]) == 1) { i++; }
    fclose(fp);
    if (i != 120) { printf("Error: Expected 120 values in disp.txt, but found %d\n", i); exit(EXIT_FAILURE); }

    FILE* fpq = fopen("./grid.txt", "r");
    if (fpq == NULL) { printf("Error: could not open grid.txt\n"); return 1; }
    while (j < 30 && fscanf(fpq, "%lf", &b[j]) == 1) { j++; }
    fclose(fpq);
    if (j != 30) { printf("Error: Expected 30 values in grid.txt, but found %d\n", j); exit(EXIT_FAILURE); }

    Parameter grids[10];
    for (int t = 0; t < 10; ++t) { grids[t].start = b[3*t+0]; grids[t].end = b[3*t+1]; grids[t].step = b[3*t+2]; }
    Constraint cons[10];
    for (int r = 0; r < 10; ++r) {
        for (int c = 0; c < 10; ++c) cons[r].c[c] = a[r*12 + c];
        cons[r].d = a[r*12 + 10];
        cons[r].ey = a[r*12 + 11];
    }

    double kk = 0.3;
    clock_gettime(CLOCK_MONOTONIC_RAW, &begin_grid);
    gridloopsearch(grids, cons, kk);
    clock_gettime(CLOCK_MONOTONIC_RAW, &end_main);
    printf("Total time = %f seconds\n", (end_main.tv_nsec - begin_grid.tv_nsec)/NSEC_SEC_MUL + (end_main.tv_sec - begin_grid.tv_sec));
    return 0;
}

void gridloopsearch(const Parameter grid[10], const Constraint cons[10], double kk) {
    double E[10]; for (int i = 0; i < 10; ++i) E[i] = kk * cons[i].ey;
    int S[10]; for (int t = 0; t < 10; ++t) { double span = grid[t].end - grid[t].start; S[t] = (int)std::floor(span / grid[t].step); if (S[t] < 0) S[t] = 0; }
    std::vector<double> X[10];
    for (int t = 0; t < 10; ++t) { X[t].resize(S[t]); for (int r = 0; r < S[t]; ++r) X[t][r] = grid[t].start + r * grid[t].step; }

    FILE* fptr = fopen("./results-v2.txt", "w");
    if (fptr == NULL) { printf("Error in creating file !"); exit(1); }

    long long pnts = 0;

    #pragma omp parallel
    {
        double B1[10], B2[10], B3[10], B4[10], B5[10], B6[10], B7[10], B8[10], B9[10];
        #pragma omp for collapse(3) schedule(static) reduction(+:pnts)
        for (int r1 = 0; r1 < S[0]; ++r1) {
            for (int r2 = 0; r2 < S[1]; ++r2) {
                for (int r3 = 0; r3 < S[2]; ++r3) {
                    const double x1 = X[0][r1], x2 = X[1][r2], x3 = X[2][r3];
                    for (int i = 0; i < 10; ++i) { B1[i] = cons[i].c[0]*x1; B2[i] = B1[i] + cons[i].c[1]*x2; B3[i] = B2[i] + cons[i].c[2]*x3; }
                    for (int r4 = 0; r4 < S[3]; ++r4) {
                        const double x4 = X[3][r4];
                        for (int i = 0; i < 10; ++i) B4[i] = B3[i] + cons[i].c[3]*x4;
                        for (int r5 = 0; r5 < S[4]; ++r5) {
                            const double x5 = X[4][r5];
                            for (int i = 0; i < 10; ++i) B5[i] = B4[i] + cons[i].c[4]*x5;
                            for (int r6 = 0; r6 < S[5]; ++r6) {
                                const double x6 = X[5][r6];
                                for (int i = 0; i < 10; ++i) B6[i] = B5[i] + cons[i].c[5]*x6;
                                for (int r7 = 0; r7 < S[6]; ++r7) {
                                    const double x7 = X[6][r7];
                                    for (int i = 0; i < 10; ++i) B7[i] = B6[i] + cons[i].c[6]*x7;
                                    for (int r8 = 0; r8 < S[7]; ++r8) {
                                        const double x8 = X[7][r8];
                                        for (int i = 0; i < 10; ++i) B8[i] = B7[i] + cons[i].c[7]*x8;
                                        for (int r9 = 0; r9 < S[8]; ++r9) {
                                            const double x9 = X[8][r9];
                                            for (int i = 0; i < 10; ++i) B9[i] = B8[i] + cons[i].c[8]*x9;
                                            for (int r10 = 0; r10 < S[9]; ++r10) {
                                                const double x10 = X[9][r10];
                                                bool ok = true;
                                                for (int i = 0; i < 10; ++i) {
                                                    double qi = std::fabs(B9[i] + cons[i].c[9]*x10 - cons[i].d);
                                                    if (qi > E[i]) { ok = false; break; }
                                                }
                                                if (!ok) continue;
                                                #pragma omp critical
                                                {
                                                    std::fprintf(fptr, "%.10g\t%.10g\t%.10g\t%.10g\t%.10g\t%.10g\t%.10g\t%.10g\t%.10g\t%.10g\n",
                                                                 X[0][r1], X[1][r2], X[2][r3], X[3][r4], X[4][r5], X[5][r6], X[6][r7], X[7][r8], X[8][r9], X[9][r10]);
                                                    pnts++;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fclose(fptr);
    std::printf("result pnts: %lld\n", pnts);
}
