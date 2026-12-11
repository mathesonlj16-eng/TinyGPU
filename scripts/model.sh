#!/usr/bin/env bash
set -eu
mkdir -p models
file=models/Qwen3.5-2B-Q4_K_M.gguf
url=https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/f6d5376be1edb4d416d56da11e5397a961aca8ae/Qwen3.5-2B-Q4_K_M.gguf
sum=aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223
if [ ! -f "$file" ]; then
  curl -fL --retry 3 -C - "$url" -o "$file.part"
  echo "$sum  $file.part" | sha256sum -c -
  mv "$file.part" "$file"
fi
echo "$sum  $file" | sha256sum -c -
