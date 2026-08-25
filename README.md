# perf-kernels

Performance-engineering portfolio: a 5-stage optimization ladder (baseline →
CPU-opt → SIMD → OpenMP → CUDA) applied to 8 ops, plus locks, false-sharing,
and a 10-D constrained grid search taken through CPU-serial → OpenMP →
4 CUDA variants (naive, optimized split, UVM, Thrust).

Nothing in this zip has been run on a real multi-core / GPU machine. Every
CPU-side file was compiled and correctness-checked on a 1-core sandbox during
development (see per-directory notes below for exact results); every CUDA
file was written and structurally reviewed but never compiled (no nvcc/GPU
available where this was built). Run the commands below on your machine and
treat any failure as a real bug report.

## 1. ops/ — the 8-op, 5-stage ladder

```
cd ops
make bench THREADS=$(nproc) BENCH_REPS=7          # CPU: stages 1-4, all 8 ops
```
Writes `results/cpu_results.csv`. Override sizes per op with `SIZES="..."`,
or run one op with `make bench-gemm THREADS=8`.

```
make -f Makefile.cuda ARCH=sm_86 bench             # GPU: stage 5, all 8 ops
```
Set `ARCH` to match your device (sm_70 V100, sm_80 A100, sm_86 A40/3090,
sm_89 L40S/4090, sm_90 H100) — a mismatch silently JITs and the timings stop
meaning anything. This has never been compiled; if `make -f Makefile.cuda all`
fails, send me the error.

Known gaps: `gradient3d` was folded into `stencil3d` as a documented decision
(it's a strict subset — a 2-point stencil along one axis), not built out
separately. All 8 CPU ops are correctness-checked against their own stage-1
baseline (140/140 checks passed during development).

## 2. grid-search/ — CPU serial/OpenMP → CUDA v1-v4

```
cd grid-search
make -f Makefile.cpu verify                        # fast, small synthetic grid
make -f Makefile.cpu bench                          # real data — see warning below
```
`verify` confirms v0/v1/v2 report *identical point sets* on a small synthetic
grid (59049 combos) — done and passing during development. `bench` runs the
shipped `data/grid.txt` (13 steps × 10 dims ≈ 137 **billion** combinations) —
this is not a quick sanity check, expect a long run; it writes results
incrementally so Ctrl-C is safe.

```
cd cuda
make -f Makefile.cuda verify ARCH=sm_86             # needs results-v0.txt first
```
Every CUDA version calls `verify_results()` itself (sorts + diffs against
`results-v0.txt`, 1e-6 tol, prints PASSED/FAILED) — the Makefile only makes
sure that reference file exists before running them, either by copying the
one already in `data/results-v0.txt` or by you running `make -f Makefile.cpu
bench` first for a fresh one.

## 3. locks/ and false-sharing/ — used as-is per your assignment reports

```
cd locks
make verify        # small N, fast: checks Var1/Var2 correctness for all 6 locks
make bench          # assignment's real N=10,000,000 / 8 threads — needs real cores
```
All 6 lock implementations (pthread mutex, Filter, Bakery, TAS spinlock,
ticket, array-queue) were correctness-verified during development at
N=2000/4 threads: every one produced the exact expected `Var1=8000, Var2=1`.

```
cd false-sharing
make verify         # test1 dataset, checked against an independent count
make run-test2       # larger dataset — this is the one worth profiling with
                      # perf c2c / perf stat, per your original reports
```
One data bug was found and fixed here: `data/prob2-test2/input` had
hardcoded absolute Mac paths from the original assignment machine, which
made every file open fail on any other machine. Rewritten to relative
filenames (matching `test1`'s convention) and reverified — 622,009 total
lines, matching a plain `wc -l` sum of the five source files.

The original `perf c2c` / `perf stat` reports from your assignment are kept
as-is in `false-sharing/results/` — use those for the report narrative rather
than regenerating them, since `perf` output is machine-specific anyway.

## Layout
```
ops/            8 ops × 4 CPU stages (+ Makefile) and CUDA stage (+ Makefile.cuda)
grid-search/    CPU v0-v2 (+ Makefile.cpu), CUDA v1-v4 (+ cuda/Makefile.cuda)
locks/          6 lock implementations, as-shipped, + Makefile
false-sharing/  wordcount + perf reports, as-shipped, + Makefile
common/         shared CPU (bench.h) and CUDA (cuda_utils.cuh) harness code
docs/           original assignment PDFs, renamed by topic
```
