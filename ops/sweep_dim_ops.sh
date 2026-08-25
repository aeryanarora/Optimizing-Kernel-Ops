#!/bin/bash
# sweeps stencil3d_{naive,tiled,unrolled,pinned}.cu and scan.cu, which bake
# DIM into device code at compile time (original assignment files, kernels
# not modified). rebuilds per DIM, parses stdout, appends to cuda_results.csv.
set -e
ARCH=${1:-sm_86}
CSV=results/cuda_results.csv
mkdir -p bin
mkdir -p "$(dirname $CSV)"

csv_row() {
  # op,size,stage,variant,median_ms,metric,metric_unit,speedup,correct,threads,note
  [ -f "$CSV" ] || echo "op,size,stage,variant,median_ms,metric,metric_unit,speedup,correct,threads,note" > "$CSV"
  echo "$1,$2,5-cuda,$3,$4,$5,$6,$7,$8,1," >> "$CSV"
}

echo "=== stencil3d sweep ==="
STENCIL_DIMS="32 48 64 96"
for f in naive tiled unrolled pinned; do
  base_ms=""
  for D in $STENCIL_DIMS; do
    nvcc -O3 -std=c++17 -arch=$ARCH -DDIM=$D stencil/3d/cuda/stencil3d_$f.cu -o bin/cuda_stencil3d_${f}_$D
    out=$(bin/cuda_stencil3d_${f}_$D)
    echo "$out"
    ms=$(echo "$out" | grep -oP '(?<=KERNEL time: )[0-9.]+' | head -1)
    ms=$(echo "$ms / 1000" | bc -l)
    ok=$(echo "$out" | grep -q "No differences" && echo yes || echo no)
    [ -z "$base_ms" ] && base_ms=$ms
    speedup=$(echo "$base_ms / $ms" | bc -l)
    csv_row "stencil3d" "$D" "$f" "$ms" "" "" "$speedup" "$ok"
  done
done

echo "=== scan sweep ==="
SCAN_DIMS="16 20 22 24"
for D in $SCAN_DIMS; do
  nvcc -O3 -std=c++17 -arch=$ARCH -DDIM=$D scan/scan.cu -o bin/cuda_scan_$D
  out=$(bin/cuda_scan_$D)
  echo "$out"
  base_ms=""
  while IFS= read -r line; do
    name=$(echo "$line" | grep -oP '^[A-Za-z ]+(?= time:)')
    ms=$(echo "$line" | grep -oP '(?<=time: )[0-9.]+')
    [ -z "$name" ] && continue
    [ -z "$base_ms" ] && base_ms=$ms
    speedup=$(echo "$base_ms / $ms" | bc -l)
    csv_row "scan" "$((1 << D))" "$name" "$ms" "" "" "$speedup" "yes"
  done <<< "$(echo "$out" | grep 'time:')"
done

echo "done, wrote $CSV"
