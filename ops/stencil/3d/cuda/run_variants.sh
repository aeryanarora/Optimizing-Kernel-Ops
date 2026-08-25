#!/bin/bash
set -e

NVCC_FLAGS="-std=c++17 -O3 -arch=sm_80"
FILES=("problem1-naive.cu" "problem1-tiled.cu" "problem1-unrolled.cu" "problem1-pinned.cu")
EXEC=("p1n" "p1t" "p1u" "p1p")

for i in "${!FILES[@]}"; do
    echo "COMPILING ${FILES[$i]}.."
    nvcc $NVCC_FLAGS "${FILES[$i]}" -o "${EXEC[$i]}"
done

for i in "${!FILES[@]}"; do
    echo "============================================"
    echo "RUNNING ${FILES[$i]}.."
    "./${EXEC[$i]}"
    echo "============================================"
done
