#!/usr/bin/env bash
set -eu
root=$(pwd)
cd "$HOME/.cache/tinygpu/phase3"
cuda=/usr/local/cuda-13.2
"$cuda/bin/cuobjdump" -xelf all mmvq.cu.o
cubin=mmvq.cu.1.sm_75.cubin
sym=$(nm "$cubin" | awk '$2 == "t" && $3 ~ /^_Z13q6_k_row_pair/ {print $3}')
g++ "$root/phase3/guard.cpp" -I"$cuda/include" -L/usr/lib/wsl/lib -lcuda -o guard
for n in 1 2 3 17 248319 248320; do
    for side in 0 1; do ./guard "$cubin" "$sym" "$side" "$n"; done
done
