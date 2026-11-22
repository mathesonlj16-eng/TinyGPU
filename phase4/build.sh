#!/usr/bin/env bash
set -eu
s=$HOME/.cache/tinygpu/llama.cpp
d=$HOME/.cache/tinygpu/phase4
mkdir -p "$d"
test "$(git -C "$s" rev-parse HEAD)" = b052049276778d47eb216739c9e1537d764c5585
sha256sum -c phase2/model.sha256
echo "f5a871c2e1ba99792d54ae9371f8408c79e621e0c074a2c3bf53db51aa5e8d77  $s/build132/bin/libggml-cuda.so.1" | sha256sum -c -
g++ -O3 -std=c++17 phase4/generate.cpp -I"$s/include" -I"$s/ggml/include" -I/usr/local/cuda-13.2/include -L"$s/build132/bin" -Wl,-rpath,"$s/build132/bin" -lllama -lggml -ldl -o "$d/generate"
ldd "$d/generate"
sha256sum "$d/generate"
cat /sys/class/power_supply/AC1/online
nvidia-smi --query-gpu=name,compute_cap,driver_version,power.limit --format=csv
