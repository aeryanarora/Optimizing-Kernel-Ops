# Optimizing-Kernel-Ops

Eight compute kernels, one optimization methodology: scalar baseline → cache
blocking → AVX2/FMA SIMD → OpenMP → CUDA. Every stage is checked against the
scalar baseline for correctness before its speedup counts for anything.

Run on a 13th Gen i7-13700 (16 cores / 24 threads, AVX2+FMA) and an NVIDIA
A40 (84 SMs, 696 GB/s). Every number below is measured, not estimated.

---

## The headline result

A 10-dimensional constrained grid search — 137 billion candidate
combinations — implemented 6 independent ways: CPU serial, CPU OpenMP, and
4 CUDA variants (naive, optimized, Unified Memory, Thrust). All six return
the **exact same 11,608-point solution set**, verified by set comparison
across two different machines.

| implementation | points found | matches reference |
|---|---|---|
| CPU serial (reference) | 11,608 | — |
| CPU OpenMP | 11,608 | ✅ exact |
| CUDA naive | 11,608 | ✅ exact |
| CUDA optimized split | 11,608 | ✅ exact |
| CUDA Unified Memory | 11,608 | ✅ exact |
| CUDA Thrust | 11,608 | ✅ exact |

Not "the counts match" — the actual 11,608-point sets are byte-identical
across every implementation, on both CPU and GPU. That's the strongest claim
in this repo: correctness that survives a full architecture change, not just
a recompile.

---

## GEMM: the full ladder, compounding

![GEMM CPU ladder](assets/gemm_cpu_ladder.png)

Each stage's gain is real and additive: cache blocking alone barely moves
the needle (43 GFLOP/s), because the real bottleneck at N=1536 is data
movement, not instruction count — AVX2/FMA packing fixes that (81 GFLOP/s),
and OpenMP then scales the fixed, cache-efficient kernel across cores
(560 GFLOP/s). **572× total, over naive scalar.**

GPU tells a different story depending on problem size:

![GEMM CPU vs GPU](assets/gemm_cpu_vs_gpu.png)

The A40 loses to the 24-thread CPU below N≈512 — kernel launch overhead and
under-filled SMs dominate at small sizes — and only pulls ahead once the
problem is big enough to fill the device. Reporting "GPU is always faster"
would have been the easier, less honest headline.

---

## Every kernel, summarized

| op | best CPU speedup vs scalar | best GPU throughput | correctness |
|---|---|---|---|
| gemm | **572×** (AVX2+FMA+OpenMP) | 697 GFLOP/s (A40) | ✅ |
| conv2d | 16× | 2139 GFLOP/s (A40) | ✅ |
| transpose | 20× | 91 GB/s (A40) | ✅ |
| attention | 10× | 84 GFLOP/s (A40, online-softmax) | ✅ |
| stencil3d | 6.7× | verified 32³–96³ (A40) | ✅ |
| conv3d | 3.4× | 1623 GFLOP/s (A40) | ✅ |
| stencil2d | 1.4× | — | ✅ |
| scan | 1.09× (SIMD > OpenMP here) | verified, 1 size only | ✅ |

140/140 CPU correctness checks passed. Every GPU kernel checked against a
CPU reference per run.

**One open item, disclosed rather than smoothed over:** conv2d/conv3d's
shared-memory-tiled GPU kernel loses to the naive kernel at every size
tested (up to 4× slower) — the opposite of what tiling is designed to do.
Still correct, just not yet explained; needs `ncu` profiling before drawing
a conclusion.

---

## Structure

```
ops/            8 kernels x 4 CPU stages + CUDA stage, common harness in common/
grid-search/    the 6-way verified search: CPU v0-v2, CUDA v1-v4
locks/          6 mutual-exclusion implementations, correctness-verified
false-sharing/  perf c2c / perf stat analysis
results/        raw CSVs and grid-search output backing every table above
```

Build instructions live in each subdirectory's own short section — this
README is about what the numbers say, not how to reproduce them.
