#!/bin/bash
set -e
NVCC_FLAGS="-O3 -std=c++17 -arch=sm_80"
for x in {5..35}; do
    nvcc $NVCC_FLAGS -DDIM=$x problem2.cu -o problem2
    echo "--------------N = 2^$x-------------------"
    ./problem2
    echo
done
rm ./problem2