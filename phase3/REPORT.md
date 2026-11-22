# Phase 3 · One warp per output row

**Retain the original two-warp baseline and close the warp-configuration investigation.** The row-pair kernel passed correctness checks and ran faster in every profile pair. It also improved complete-model decode in nine of ten unprofiled pairs. Its median paired TG64 gain of 1.70% fell short of the 2% practical threshold selected for this experiment before the unprofiled timing campaign. This is a small positive result for the exact model and GPU.

| Measurement | Original | Row-pair variant |
|---|---:|---:|
| Q6_K kernel, median process mean | 3.2515 ms | 3.0684 ms |
| TG64, median [min, max] tok/s | 85.68 [84.27, 86.07] | 87.11 [85.78, 87.81] |
| PP256, median [min, max] tok/s | 408.14 [405.95, 410.30] | 407.91 [405.60, 410.71] |
| Sampled device peak in every process | 1,451 MiB | 1,451 MiB |
| Grid X × threads per block | 248,320 × 64 | 124,160 × 64 |
| Registers/thread, static shared bytes/block | 52, 128 | 46, 0 |
| Theoretical resident blocks/SM, warps/SM | 16, 32 | 16, 32 |

## What changed

Each of the two warps in a block now computes an independent full row using the existing Q6_K × Q8_1 dot-product primitive. The warp-local reduction produces one logit. The original SM75 path splits each row across both warps, uses shared memory and a block barrier, and launches one block per row. The patch is isolated to the unfused 2,048 × 248,320 output-head case. Both the model checksum and the executable match Phase 1. The baseline CUDA backend hash matches Phase 2. [Mapping, upstream approaches and row-coverage argument](mapping.md) · [Source diff](row-pair.patch) · [Binary hashes](binaries.sha256)

## Evidence and interpretation

Ten fresh process pairs per metric used counterbalanced order with five baseline-first and five variant-first pairs. The unprofiled comparison used eight affinity-bound threads, full GPU offload, batch 256, microbatch 128, flash attention off, separate PP256 and TG64 workloads, upstream warm-up and five seconds between processes. All 20 unprofiled processes exited successfully. Dynamic GPU clocks spanned 300–1,785 MHz and sampled temperature spanned 55–66 °C across process lifetimes, including idle and load. The host was on AC. Power and temperature traces are archived. The same-session baseline accounts for machine variation since Phase 1. [Individual timings, order and telemetry ranges](runs/20261122T030206Z/individual.csv)

Paired TG64 differences had a median of +1.46 tok/s. The median paired percentage change was +1.70%, with a 97.85% distribution-free sign interval of [+1.03%, +3.26%] assuming independent pairs. Baseline-first pairs gave +1.79% and variant-first pairs +1.46% by median. Sample SD for TG64 was 0.64 and 0.53 tok/s respectively. The data support a positive effect, but the practical threshold lies inside the interval and the point estimate misses it. The probe measured short synthetic inference on one laptop. [Decision rule](criteria.txt) · [Statistics](performance.txt)

Profiling used ten additional balanced pairs, split into four pairs before and six after the unprofiled campaign. For each process, the mean covered 64 target launches after removing the first warm-up launch. The row-pair kernel was faster in 10/10 pairs, with median paired latency change −5.68%. Every trace pair had identical kernel counts by base name and geometry outside the target. The SASS contains a block barrier in the baseline and none in the variant. Both compiled kernels use zero local bytes/thread and zero dynamic shared memory. The driver predicts 32/32 resident warps in both cases. Achieved occupancy, DRAM throughput and stall reasons were unavailable. Removing the shared reduction is consistent with the observed latency reduction. Fixed-K specialization also changes generated code. [Profile pairs and raw traces](profiles/) · [Driver resource query](resources.txt)

The median kernel time saved was approximately 0.18 ms per token. The reciprocal median TG rates imply about 11.67 and 11.48 ms per token end to end. These separate experiments agree in scale. Profiling overhead and shared-host variability preclude interpreting that agreement as exact causal accounting.

## Correctness and limits

Across eight deterministic sequential tokens, all 1,986,560 logits were finite, maximum absolute error was 1.90735e−6 against the established 1e−4 limit, and RMS error was 2.30052e−7. Top-token IDs matched at all eight positions. Twelve separate direct launches validated lower and upper boundaries against an exact row-dependent oracle, including one row, odd final blocks and full-size output. All synchronized successfully. WDDM blocked Compute Sanitizer debugger attachment. Guarded launches cover the tested kernel and inputs, with full-runtime sanitizer coverage still unavailable. [Logit comparison](correctness/comparison.txt) · [Boundary results](guard.log) · [Sanitizer diagnostic](correctness/memcheck.log)

## Recommended next action

Investigate the transfer of full logits during real single-stream greedy generation. The original trace recorded one 993,280-byte device-to-host copy per token, exactly 248,320 float logits, averaging 0.151 ms per copy. Compare host greedy selection with llama.cpp's existing backend sampler chain on identical prompts. Verify identical emitted token IDs, trace whether the full-vector copy disappears, and time unprofiled inter-token latency including sampling. The copy duration bounds the portion attributable to that transfer alone. Any CPU sampling savings need their own measurement. This probes a different interface between GPU inference and token selection. [Transfer evidence](logit-copies.txt) · [Reproduction commands for Phase 3](reproduce.md)
