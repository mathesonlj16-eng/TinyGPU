#!/usr/bin/env bash
set -eu
src=${TINYGPU_CACHE:-$HOME/.cache/tinygpu}/llama.cpp
rev=b052049276778d47eb216739c9e1537d764c5585
mkdir -p "$src"
git -C "$src" init -q
git -C "$src" fetch --depth=1 https://github.com/ggml-org/llama.cpp "$rev"
git -C "$src" checkout -q --detach "$rev"
cmake -S "$src" -B "$src/build132" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.2/bin/nvcc -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_CUDA_FA_ALL_QUANTS=OFF
cmake --build "$src/build132" --target llama-bench -j6
