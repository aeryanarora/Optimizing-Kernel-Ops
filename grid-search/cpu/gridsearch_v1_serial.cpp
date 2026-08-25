#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>
#include <sstream>
#include <fstream>
#include <iostream>
#include <iomanip>

#define NSEC_SEC_MUL (1.0e9)

struct Parameter {
    double start;
    double end;
    double step;
};

struct Constraint {
    double c[10];
    double d;
    double ey;
};

void gridloopsearch(const Parameter grid[10], const Constraint constraints[10], double kk);

struct timespec begin_grid, end_main;
double a_disp[120];
double b_grid[30];

int main() {

    FILE* fp = fopen("./disp.txt", "r");
    if (!fp) { printf("Error: could not open disp.txt\n"); return 1; }
    for (int i = 0; i < 120 && fscanf(fp, "%lf", &a_disp[i]) == 1; i++);
    fclose(fp);


    FILE* fp2 = fopen("./grid.txt", "r");
    if (!fp2) { printf("Error: could not open grid.txt\n"); return 1; }
    for (int i = 0; i < 30 && fscanf(fp2, "%lf", &b_grid[i]) == 1; i++);
    fclose(fp2);


    Parameter grids[10];
    for (int i = 0; i < 10; ++i) {
        grids[i].start = b_grid[i*3 + 0];
        grids[i].end   = b_grid[i*3 + 1];
        grids[i].step  = b_grid[i*3 + 2];
    }

    Constraint cons[10];
    for (int i = 0; i < 10; ++i) {
        for (int j = 0; j < 10; ++j) cons[i].c[j] = a_disp[i*12 + j];
        cons[i].d  = a_disp[i*12 + 10];
        cons[i].ey = a_disp[i*12 + 11];
    }

    double kk = 0.3;

    clock_gettime(CLOCK_MONOTONIC_RAW, &begin_grid);
    gridloopsearch(grids, cons, kk);
    clock_gettime(CLOCK_MONOTONIC_RAW, &end_main);

    printf("Total time = %f seconds\n",
           (end_main.tv_nsec - begin_grid.tv_nsec)/NSEC_SEC_MUL +
           (end_main.tv_sec - begin_grid.tv_sec));
    return 0;
}

void gridloopsearch(const Parameter grid[10], const Constraint constraints[10], double kk) {

    double E[10];
    for (int i=0;i<10;++i) E[i] = kk * constraints[i].ey;


    int S[10];
    std::vector<double> X[10];
    for (int t=0;t<10;++t){
        double span = grid[t].end - grid[t].start;
        int s = (int)std::floor(span / grid[t].step);
        if (s < 0) s = 0;
        S[t] = s;
        X[t].resize(s);
        for (int r=0;r<s;++r)
            X[t][r] = grid[t].start + r * grid[t].step;
    }

    std::ostringstream out;
    long long pnts = 0;

    double B1[10], B2[10], B3[10], B4[10], B5[10], B6[10], B7[10], B8[10], B9[10];

    for (int r1=0; r1<S[0]; ++r1) {
        const double x1 = X[0][r1];
        for (int i=0;i<10;++i) B1[i] = constraints[i].c[0]*x1;

        for (int r2=0; r2<S[1]; ++r2) {
            const double x2 = X[1][r2];
            for (int i=0;i<10;++i) B2[i] = B1[i] + constraints[i].c[1]*x2;

            for (int r3=0; r3<S[2]; ++r3) {
                const double x3 = X[2][r3];
                for (int i=0;i<10;++i) B3[i] = B2[i] + constraints[i].c[2]*x3;

                for (int r4=0; r4<S[3]; ++r4) {
                    const double x4 = X[3][r4];
                    for (int i=0;i<10;++i) B4[i] = B3[i] + constraints[i].c[3]*x4;

                    for (int r5=0; r5<S[4]; ++r5) {
                        const double x5 = X[4][r5];
                        for (int i=0;i<10;++i) B5[i] = B4[i] + constraints[i].c[4]*x5;

                        for (int r6=0; r6<S[5]; ++r6) {
                            const double x6 = X[5][r6];
                            for (int i=0;i<10;++i) B6[i] = B5[i] + constraints[i].c[5]*x6;

                            for (int r7=0; r7<S[6]; ++r7) {
                                const double x7 = X[6][r7];
                                for (int i=0;i<10;++i) B7[i] = B6[i] + constraints[i].c[6]*x7;

                                for (int r8=0; r8<S[7]; ++r8) {
                                    const double x8 = X[7][r8];
                                    for (int i=0;i<10;++i) B8[i] = B7[i] + constraints[i].c[7]*x8;

                                    for (int r9=0; r9<S[8]; ++r9) {
                                        const double x9 = X[8][r9];
                                        for (int i=0;i<10;++i) B9[i] = B8[i] + constraints[i].c[8]*x9;

                                        for (int r10=0; r10<S[9]; ++r10) {
                                            const double x10 = X[9][r10];

                                            bool ok = true;
                                            for (int i=0;i<10;++i) {
                                                double qi = std::fabs(B9[i] + constraints[i].c[9]*x10 - constraints[i].d);
                                                if (qi > E[i]) { ok = false; break; }
                                            }
                                            if (!ok) continue;

                                            ++pnts;
                                            out << x1 << '\t' << x2 << '\t' << x3 << '\t' << x4 << '\t'
                                                << x5 << '\t' << x6 << '\t' << x7 << '\t' << x8 << '\t'
                                                << x9 << '\t' << x10 << '\n';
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

    std::ofstream f("results-v1.txt", std::ios::binary);
    f << out.str();
    f.close();

    std::printf("result pnts: %lld\n", pnts);
}
