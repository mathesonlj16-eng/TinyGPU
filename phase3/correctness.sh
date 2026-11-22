#!/usr/bin/env bash
set -eu
s=$HOME/.cache/tinygpu/llama.cpp
e=$HOME/.cache/tinygpu/phase3
b=$s/build132/bin
d=phase3/correctness
mkdir -p "$d"
g++ phase2/logits.cpp -I"$s/include" -I"$s/ggml/include" -L"$b" -Wl,-rpath,"$b" -lllama -lggml -o "$e/logits"
model=models/Qwen3.5-2B-Q4_K_M.gguf
for label in baseline rowpair; do
  lib=$b
  if [ "$label" = rowpair ]; then lib="$e:$b"; fi
  export LD_LIBRARY_PATH="$lib"
  ldd "$e/logits" > "$d/$label.ldd"
  grep -Fq "libggml-cuda.so.1 => ${lib%%:*}/libggml-cuda.so.1" "$d/$label.ldd"
  taskset -c 0,2,4,6,8,10,12,14 "$e/logits" "$model" "$d/$label.f32" > "$d/$label.log" 2>&1
done
/usr/local/cuda-13.2/bin/compute-sanitizer --tool memcheck --error-exitcode 86 --kernel-name 'kns=q6_k_row_pair' "$e/logits" "$model" "$e/sanitized.f32" > "$d/memcheck.log" 2>&1
