#!/usr/bin/env bash
BIN=./prob1
TRIALS=5
delta=(4 8 16 24 32 40 48 56)
SIZE=32768
best_avg_tcm=999999999999
best_l1=0
best_l2=0
best_l3=0
best_t=0
best_cfg=""

sum_time=0
sum_l1=0
sum_l2=0
sum_l3=0
for ((t=1; t<=TRIALS; t++)); do
  out="$($BIN 1 1 1)"
  l1=${out#*L1_TCM=}; l1=${l1%%[^0-9]*}
  l2=${out#*L2_TCM=}; l2=${l2%%[^0-9]*}
  l3=${out#*L3_TCM=}; l3=${l3%%[^0-9]*}
  tval=${out#*time=};  tval=${tval%%[^0-9.]*}
  sum_time=$(awk -v a="$sum_time" -v b="$tval" 'BEGIN{printf "%.6f", a+b}')
  sum_l1=$(( sum_l1 + l1 ))
  sum_l2=$(( sum_l2 + l2 ))
  sum_l3=$(( sum_l3 + l3 ))
done
avg_time=$(awk -v s="$sum_time" -v n="$TRIALS" 'BEGIN{printf "%.3f", s/n}')
avg_l1=$(( sum_l1 / TRIALS ))
avg_l2=$(( sum_l2 / TRIALS ))
avg_l3=$(( sum_l3 / TRIALS ))
avg_tcm=$(( (sum_l1 + sum_l2 + sum_l3) / TRIALS ))
echo "NAIVE : blockHeight=1 blockWidth=1 blockDepth=1  avg_time=${avg_time}ms  avg_L1_TCM=$avg_l1 avg_L2_TCM=$avg_l2 avg_L3_TCM=$avg_l3"
if (( avg_tcm < best_avg_tcm )); then
  best_avg_tcm=$avg_tcm
  best_cfg="1 1 1"
  best_l1=$avg_l1
  best_l2=$avg_l2
  best_l3=$avg_l3
  best_t=$avg_time
fi

for bi in "${delta[@]}"; do
  for bj in "${delta[@]}"; do
    for bk in "${delta[@]}"; do
      sum_time=0
      sum_l1=0
      sum_l2=0
      sum_l3=0
      if (( 2*bi*bj*bk <= SIZE )); then
        for (( t=1; t<=TRIALS; t++ )); do
          out="$($BIN $bi $bj $bk)"
          l1=${out#*L1_TCM=}; l1=${l1%%[^0-9]*}
          l2=${out#*L2_TCM=}; l2=${l2%%[^0-9]*}
          l3=${out#*L3_TCM=}; l3=${l3%%[^0-9]*}
          tval=${out#*time=};  tval=${tval%%[^0-9.]*}
          sum_time=$(awk -v a="$sum_time" -v b="$tval" 'BEGIN{printf "%.6f", a+b}')
          sum_l1=$(( sum_l1 + l1 ))
          sum_l2=$(( sum_l2 + l2 ))
          sum_l3=$(( sum_l3 + l3 ))
        done
        avg_time=$(awk -v s="$sum_time" -v n="$TRIALS" 'BEGIN{printf "%.3f", s/n}')
        avg_l1=$(( sum_l1 / TRIALS ))
        avg_l2=$(( sum_l2 / TRIALS ))
        avg_l3=$(( sum_l3 / TRIALS ))
        avg_tcm=$(( (sum_l1 + sum_l2 + sum_l3) / TRIALS ))
        echo "blockHeight=$bi blockWidth=$bj blockDepth=$bk  avg_time=${avg_time}ms  avg_L1_TCM=$avg_l1 avg_L2_TCM=$avg_l2 avg_L3_TCM=$avg_l3"
        if (( avg_tcm < best_avg_tcm )); then
          best_avg_tcm=$avg_tcm
          best_cfg="$bi $bj $bk"
          best_l1=$avg_l1
          best_l2=$avg_l2
          best_l3=$avg_l3
          best_t=$avg_time
        fi
      fi
    done
  done
done

echo
echo "BEST (min avg TCM): blockHeight blockWidth blockDepth = $best_cfg   avg_TCM=$best_avg_tcm avg_L1_TCM=$best_l1 avg_L2_TCM=$best_l2 avg_L3_TCM=$best_l3 avg_time=$best_t"
