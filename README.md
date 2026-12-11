# TinyGPU

Reproducible CUDA inference research on a 4 GiB NVIDIA GTX 1650 (SM75), using Qwen3.5-2B and a pinned llama.cpp revision. This is a research harness and collection of experimental backend patches, not a standalone inference engine.

## Results at a glance

| Experiment | Result | Decision |
|---|---|---|
| Full GPU offload vs CPU | 85.28 vs 21.97 tok/s (3.88×), synthetic TG64 | Upstream baseline |
| Four-warps per output row | Kernel latency +9.0%; TG64 group median −1.42% | Reject |
| One warp per row, two rows per block | Kernel paired latency −5.68%; TG64 paired gain +1.70% | Retain baseline |
| CUDA greedy sampling | +1.96% story / +1.86% science, 160 tokens | Retain CPU sampling |

The baseline speedup is upstream GPU offload, not a TinyGPU invention. The row-pair patch eliminates cross-warp reduction and static shared memory for a narrowly gated Q6_K output-head shape. The sampling experiment uses upstream backend sampling and finds that full logits still transfer to the host. Neither positive experiment met the predefined 2% practical threshold on the primary longer workloads.

## Research and reproduction

| Phase | Report | Reproduction |
|---|---|---|
| 1: Baselines and profiling | [Findings](experiments/phase-1.md) | Commands below |
| 2: Four-warp projection | [Report](phase2/REPORT.md) | [Instructions](phase2/reproduce.md) |
| 3: Warp-local row pairs | [Report](phase3/REPORT.md) | [Instructions](phase3/reproduce.md) |
| 4: CPU vs CUDA greedy sampling | [Report](phase4/REPORT.md) | [Protocol](phase4/protocol.md) |

Run Phase 1 in Ubuntu under WSL2 with the CUDA toolchain installed. The scripts use a project-specific Linux cache at `~/.cache/tinygpu`; set `TINYGPU_CACHE` to relocate it.

```bash
bash scripts/model.sh
bash scripts/build.sh
python3 scripts/bench.py
python3 scripts/summarize.py results/20261122T023848Z
python3 scripts/bench.py --profile
```

The summary command selects the archived run; new runs receive UTC directories. Phase 1 uses nine fresh processes in three order-balanced blocks, eight CPU threads, batch 256, microbatch 128, flash attention off and upstream warm-up. PP256 and TG64 are separate synthetic workloads; TG64 begins with empty context and excludes sampling and model load. GPU memory is sampled whole-device usage, not a portable capacity limit.

## Correctness and limitations

Phase 3 compared 1,986,560 finite logits across eight sequential tokens: maximum absolute error 1.90735e-6, with exact argmax agreement. Twelve guarded launches passed. Phase 4 reports matching token IDs and output bytes across 96 case executions. Compute Sanitizer could not attach under WDDM; guarded launches do not replace full-runtime sanitizer coverage. Hardware counters were unavailable. Results apply to one GPU, model and tested workloads; no long-context or endurance claim is made. Phase 2 had fixed pair order; Phase 3 counterbalanced order. See individual reports for intervals and limitations.

## Provenance

- [llama.cpp revision b052049](https://github.com/ggml-org/llama.cpp/commit/b052049276778d47eb216739c9e1537d764c5585)
- [Qwen3.5-2B Q4_K_M model revision](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/tree/f6d5376be1edb4d416d56da11e5397a961aca8ae); expected size 1,280,835,840 bytes; SHA-256 `aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223`. Download script verifies bytes before renaming.
- Environment, build and model verification records are archived in the repository. Model weights are ignored by Git.

## Release status

Private research archive undergoing public-release review. Licensing, historical log privacy and independent reproduction are not yet cleared. See [release checklist](docs/public-release-checklist.md).

## Future work

Measure usable context capacity and latency on 4 GiB hardware while holding the baseline kernel and sampler fixed.
