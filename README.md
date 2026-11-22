# TinyGPU · Phase 1

Single-stream Qwen3.5-2B text inference on a 4 GiB GTX 1650 under WSL2. Run these commands in Ubuntu from this directory. The build uses a project-specific Linux cache at `~/.cache/tinygpu`. Set `TINYGPU_CACHE` to relocate it. The scripts reuse the installed toolchain.

```bash
bash scripts/model.sh
bash scripts/build.sh
python3 scripts/bench.py
python3 scripts/summarize.py results/20261122T023848Z
python3 scripts/bench.py --profile
```

The recorded results and Phase 2 recommendation are in [Phase 1 findings](experiments/phase-1.md). The summary command above selects the archived run. Each new run gets its own UTC directory.

The timing experiment runs nine fresh llama-bench processes in three order-balanced blocks. Each process uses the upstream warm-up, eight CPU threads, logical batch 256, microbatch 128 and flash attention off. PP256 and TG64 are separate synthetic workloads. TG64 begins with an empty context. These rates exclude model loading and do not measure chat latency. The placements request CPU only, 12 GPU layers and all available GPU layers. Raw JSON, diagnostic logs, exit status, the exact command and 200 ms device telemetry are stored per process. GPU memory is the largest whole-device sample across warm-up and measurement. It can include other applications and miss short peaks. The profiler uses a separate process outside the timing blocks.

## Provenance

- Upstream [llama.cpp revision](https://github.com/ggml-org/llama.cpp/commit/b052049276778d47eb216739c9e1537d764c5585).
- Unsloth [Qwen3.5-2B Q4_K_M model revision](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/tree/f6d5376be1edb4d416d56da11e5397a961aca8ae). Expected size 1,280,835,840 bytes. The publisher’s LFS SHA-256 is `aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223`. The download script verifies the bytes before renaming the partial file.
- Host and tool versions are recorded in `docs/`. Build and model verification logs are in `results/`. Model weights and incomplete downloads are ignored by Git.
