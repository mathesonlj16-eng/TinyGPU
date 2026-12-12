# TinyGPU

How fast can a small language model run on a 4 GiB laptop GPU, and can custom CUDA kernels make it faster?

TinyGPU is a reproducible performance study of Qwen3.5-2B text generation on an NVIDIA GTX 1650 (Turing, SM75, 4 GiB) under WSL2. It pins one llama.cpp revision and one model file, measures where the time goes, and tests targeted CUDA changes against the stock kernels with controlled, repeated benchmarks. It is a research harness and a set of experimental backend patches, not a standalone inference engine.

![Phase 1 text generation speed: CPU only 21.97, partial GPU 37.87, full GPU 85.28 tokens per second](docs/phase1-tg64.svg)

## Results at a glance

| Phase | Question | Result | Decision |
|---|---|---|---|
| 1 | CPU vs partial vs full GPU offload | Full offload 85.28 tok/s vs 21.97 on CPU (3.88×), synthetic TG64 | Use upstream full offload as the baseline |
| 2 | Four warps per output row in the hottest kernel | Kernel 9.0% slower; TG64 −1.42% | Reject |
| 3 | One warp per row, two rows per block | Kernel −5.68%; TG64 +1.70% (9 of 10 pairs faster) | Keep baseline: below the 2% threshold set in advance |
| 4 | Greedy sampling on GPU instead of CPU | +1.96% and +1.86% on 160-token runs; identical outputs | Keep CPU sampling: below the 2% threshold |

The Phase 1 speedup comes from upstream GPU offload, not from TinyGPU. TinyGPU's own contribution is the measurement method and the Phase 2 to 4 experiments. Two of those produced small, consistent gains that did not clear the practical bar chosen before the timing runs. Negative and near-miss results are reported as they came out.

## How it works

1. **Baseline and profile (Phase 1).** `scripts/` fetches the pinned llama.cpp revision, builds `llama-bench` with CUDA for SM75, downloads the model and checks its SHA-256, then runs nine fresh benchmark processes in three order-balanced blocks with 200 ms GPU telemetry. An Nsight Systems trace showed one Q6_K matrix-vector kernel, the 248,320-token vocabulary projection, taking about 3.31 ms per token and roughly 30% of GPU kernel time.
2. **Kernel experiments (Phases 2 and 3).** Each patch changes only that one output-head shape on SM75 and leaves every other kernel identical, which the trace launch inventories confirm. A variant must pass a logit comparison (maximum absolute error ≤ 1e-4 and identical top tokens) and guard-page boundary launches before it is timed.
3. **Sampling experiment (Phase 4).** A small C++ generation harness compares llama.cpp's CPU greedy sampler with its CUDA backend sampler on fixed prompts, and checks that every run emits the same token IDs and bytes.
4. **Statistics.** Timing uses fresh, unprofiled processes in paired runs (counterbalanced from Phase 3 on), reporting medians, paired differences and distribution-free sign intervals. Profiling runs are kept separate from timing runs.

## Reports

| Phase | Report | Reproduction |
|---|---|---|
| 1: Baselines and profiling | [Findings](experiments/phase-1.md) | [Quick start](#quick-start) |
| 2: Four-warp projection | [Report](phase2/REPORT.md) | [Instructions](phase2/reproduce.md) |
| 3: Warp-local row pairs | [Report](phase3/REPORT.md) | [Instructions](phase3/reproduce.md) |
| 4: CPU vs CUDA greedy sampling | [Report](phase4/REPORT.md) | [Protocol](phase4/protocol.md) |

Raw JSON, logs, commands, telemetry and traces for each run sit next to its report.

## Quick start

Tested configuration: Windows with WSL2 (Ubuntu 26.04), NVIDIA GTX 1650 (SM75), CUDA 13.2 at `/usr/local/cuda-13.2`, CMake, Python 3, `git`, `curl`, and Nsight Systems (`nsys`) for profiling. `scripts/build.sh` hardcodes that CUDA path and SM75, so edit it for other setups.

```bash
bash scripts/model.sh      # downloads Qwen3.5-2B Q4_K_M (about 1.3 GB) and verifies SHA-256
bash scripts/build.sh      # builds the pinned llama.cpp llama-bench with CUDA
python3 scripts/bench.py   # nine timed processes into results/<UTC time>/
python3 scripts/summarize.py results/20261122T023848Z   # summarizes the archived run
python3 scripts/bench.py --profile                      # separate Nsight Systems trace
```

The build cache lives in `~/.cache/tinygpu`; set `TINYGPU_CACHE` to move it. Each new run gets its own UTC directory, so archived results are never overwritten.

## Limitations

- One GPU, one model, one quantization, and short synthetic or fixed-prompt workloads. No long-context, multi-user or endurance claims.
- Laptop GPU clocks and temperatures were dynamic, and the host was a shared Windows machine.
- Compute Sanitizer could not attach under WDDM, and hardware counters were unavailable (ERR_NVGPUCTRPERM). Guarded boundary launches cover only the tested kernels and inputs. Occupancy, DRAM bandwidth and stall reasons were not measured.
- Phase 2 used a fixed pair order; Phases 3 and 4 counterbalanced it.
- The results have not yet been reproduced on a second machine.

## Provenance

- [llama.cpp revision b052049](https://github.com/ggml-org/llama.cpp/commit/b052049276778d47eb216739c9e1537d764c5585)
- [Qwen3.5-2B Q4_K_M model revision](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/tree/f6d5376be1edb4d416d56da11e5397a961aca8ae); 1,280,835,840 bytes; SHA-256 `aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223`
- Toolchain, hardware and build records are in `docs/`. Model weights are not committed.

## Repository layout

```
scripts/       Phase 1 download, build, benchmark and summary scripts
experiments/   Phase 1 findings
results/       Phase 1 timing runs
profiling/     Phase 1 Nsight traces and queries
phase2/        Four-warp patch, correctness checks, runs, profiles and report
phase3/        Row-pair patch, correctness checks, runs, profiles and report
phase4/        Sampling harness, protocol, runs and report
docs/          Environment records, release checklist and static review
```

## Next

Measure how much usable context the 4 GiB card can hold before cache placement or layer offload hurts interactive latency, keeping the baseline kernel and sampler fixed.

## License

No license has been chosen yet; see the [release checklist](docs/public-release-checklist.md). The CUDA patches modify llama.cpp, which is MIT-licensed.
