#!/usr/bin/env bash
set -eu
root=$(pwd)
cd "$HOME/.cache/tinygpu/phase2"
cuda=/usr/local/cuda-13.2
"$cuda/bin/cuobjdump" -xelf all mmvq.cu.o
cubin=mmvq.cu.1.sm_75.cubin
sym=$(nm "$cubin" | awk '$3 ~ /^_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0ELi4EE/ {print $3}')
g++ "$root/phase2/guard.cpp" -I"$cuda/include" -L/usr/lib/wsl/lib -lcuda -o guard
./guard "$cubin" "$sym" 0
./guard "$cubin" "$sym" 1
