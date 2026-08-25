#!/bin/bash
set -e
NVCC_FLAGS="-std=c++17 -O3 -arch=sm_80"
for i in 1 2 4 8; do 
    for j in 1 2 4 8; do 
        for k in 1 2 4 8; do 
            echo "TILE X = $i TILE Y = $j TILE Z = $k"
            echo "-----------------------------------"
            nvcc $NVCC_FLAGS problem1-tiled.cu -Dtile_x=$i -Dtile_y=$j -Dtile_z=$k -o prob1-tile
            ./prob1-tile
            
        done
    done
done
rm ./prob1-tile