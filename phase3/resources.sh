#!/usr/bin/env bash
set -eu
root=$(pwd)
s="$HOME/.cache/tinygpu/llama.cpp"
e="$HOME/.cache/tinygpu/phase3"
cuda=/usr/local/cuda-13.2
g++ phase3/resources.cpp -I"$cuda/include" -L/usr/lib/wsl/lib -lcuda -o "$e/resources"
mkdir -p "$e/base-cubin"
(cd "$e/base-cubin" && "$cuda/bin/cuobjdump" -xelf all "$s/build132/ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/mmvq.cu.o")
for label in baseline rowpair; do
    if [ "$label" = baseline ]; then
        f="$e/base-cubin/mmvq.cu.1.sm_75.cubin"
        pattern='^_Z13mul_mat_vec_qIL9ggml_type14ELi1ELb0ELb0ELb0EE'
    else
        f="$e/mmvq.cu.1.sm_75.cubin"
        pattern='^_Z13q6_k_row_pair'
    fi
    sym=$(nm "$f" | awk -v pat="$pattern" '$2=="t" && $3 ~ pat {print $3}')
    echo "$label $sym"
    "$e/resources" "$f" "$sym"
    "$cuda/bin/cuobjdump" --dump-sass --function "$sym" "$f" > "$root/phase3/$label.sass"
done
