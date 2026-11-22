# Phase 1 findings

At the tested sequence lengths, the entire text model fits comfortably on the GTX 1650. Full offload is the throughput baseline to beat. The strongest lead is a single vocabulary-sized quantized matrix-vector operation that takes about 3.31 ms per generated token.

## Independent runs

Values are medians with the three-process minimum and maximum in parentheses. Peak device memory was identical across the three runs of each placement. Each process started at 0 MiB reported GPU use. Diagnostic logs confirmed the actual number of offloaded layers, including the output layer in the denominator.

| Placement | PP256 tokens/s | TG64 tokens/s | Sampled device peak |
|---|---:|---:|---:|
| CPU, 0/25 | 143.65 (143.38–150.54) | 21.97 (21.07–21.98) | 0 MiB |
| Partial, 12/25 | 287.96 (286.09–290.38) | 37.87 (36.70–39.27) | 1,033 MiB |
| Full, 25/25 | 407.01 (406.08–409.20) | 85.28 (83.27–85.46) | 1,451 MiB |

All nine processes completed both workloads with exit code zero. This is evidence of short-run stability. It provides no endurance or long-context result. PP and TG use synthetic tokens without sampling. The independent unit is a fresh process. Temperature and GPU clocks varied under the laptop’s performance power plan on AC. Each process had eight threads restricted to logical CPUs 0,2,…,14, one per reported physical core. A five-second interval separated processes. The first CPU run followed compilation. The small sample and shared Windows host limit precision.

The full placement increased median generation throughput by 2.25× over partial for 418 MiB more observed device memory. At full offload the loader reported 1,211.05 MiB of CUDA model buffers and a 397.85 MiB CPU-mapped buffer. Layer offload counts describe compute placement. The device peak includes runtime allocations and is sampled every 200 ms across loading, warm-up, PP and TG. It is neither host RAM nor a portable context capacity limit.

## Decode profile

A separate full-offload TG64 Nsight Systems run traced CUDA graph nodes. The trace includes model loading and one warm-up token. Quantized matrix-vector kernels accounted for 608.73 ms across 10,595 launches, or 84.6% of summed GPU kernel duration. This denominator excludes CPU gaps, transfers and other non-kernel time.

One Q6_K shape launched exactly 65 times with 248,320 blocks and 64 threads per block. Its mean duration was 3.3108 ms, totaling 215.20 ms, approximately 29.9% of all traced kernel time. The model reports a 248,320-token vocabulary and embedding width 2,048. The matching dimensions and one launch per token point to the output vocabulary projection. This identification is inferred from launch geometry and model metadata. The trace directly measures the time. The Nsight Compute probe returned ERR_NVGPUCTRPERM, leaving DRAM saturation, occupancy and instruction throughput unresolved. Host-to-device transfer statistics include model upload, and synchronization API duration includes waiting for GPU work.

## Ranked opportunities

| Rank | Candidate | Feasibility | Expected impact at tested settings | Technical novelty |
|---|---|---|---|---|
| 1 | Tune the SM75 launch geometry for the Q6_K vocabulary projection | High. One shape and a single backend dispatch path | Highest evidence for a bounded experiment. The shape occupies 29.9% of GPU kernel time. Achievable improvement is unknown | Moderate. Shape-specific tuning for an older architecture |
| 2 | Tune the fused Q4_K single-token matrix-vector path | Medium. Multiple shapes share the specialization | Potentially material. The leading fused Q4_K specialization accounts for 25.8% of kernel duration, spread over 2,665 launches | Moderate. Requires shape attribution and checking fusion behavior |
| 3 | Reuse quantized activations across projections with an identical input | Medium-low. Confirm duplicate inputs and lifetimes first | Low at this workload. All standalone Q8_1 activation quantization totals only 2.7% of kernel time | Higher. Requires graph-level reuse across consumers |

## Single Phase 2 experiment

Compare the pinned baseline against one shape-gated change to the Q6_K output projection: vary the number of cooperating warps per row from the observed two to four, keeping weights, precision, input and row coverage fixed. Confirm the operator identity with a targeted trace first. Check reference logits on fixed inputs, including maximum absolute difference and top-token agreement. Time the projection separately and compare unprofiled TG64 in at least ten interleaved paired process runs on AC, with PP256 and memory as regression checks. Report paired differences and a confidence interval. Keep the change only if end-to-end TG improves beyond run variation with acceptable numerical agreement. A faster isolated kernel alone is insufficient. No Phase 2 change has been implemented.

## Evidence

- [Nine per-process measurements](../results/summary.csv) and [raw JSON, logs, commands and telemetry](../results/20261122T023848Z/).
- [Native trace and exported Nsight summaries](../profiling/20261122T024132Z/1-full/) and [Q6_K launch-shape query](../profiling/q6-shapes.sql).
- [Toolchain and hardware](../docs/environment.txt), [build configuration](../docs/CMakeCache.txt) and [counter-access probe](../profiling/counter-probe.txt). CUDA 13.1 failed its compiler check against the installed system headers. CUDA 13.2.86 built and ran using the existing 592.00 Windows driver.

