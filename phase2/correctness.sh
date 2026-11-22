#!/usr/bin/env bash
set -eu
s=$HOME/.cache/tinygpu/llama.cpp
e=$HOME/.cache/tinygpu/phase2
b=$s/build132/bin
d=phase2/correctness
mkdir -p "$d"
g++ phase2/logits.cpp -I"$s/include" -I"$s/ggml/include" -L"$b" -Wl,-rpath,"$b" -lllama -lggml -o "$e/logits"
model=models/Qwen3.5-2B-Q4_K_M.gguf
for label in baseline four; do
  lib=$b
  if [ "$label" = four ]; then lib="$e:$b"; fi
  export LD_LIBRARY_PATH="$lib"
  ldd "$e/logits" > "$d/$label.ldd"
  grep -Fq "libggml-cuda.so.1 => ${lib%%:*}/libggml-cuda.so.1" "$d/$label.ldd"
  taskset -c 0,2,4,6,8,10,12,14 "$e/logits" "$model" "$d/$label.f32" > "$d/$label.log" 2>&1
done
/usr/local/cuda-13.2/bin/compute-sanitizer --tool memcheck --error-exitcode 86 --kernel-name 'kns=mul_mat_vec_q' "$e/logits" "$model" "$e/sanitized.f32" > "$d/memcheck.log" 2>&1
